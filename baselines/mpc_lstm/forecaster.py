"""Causal OD histories and supervised LSTM encoder–decoder for Eq. (6)."""

from collections import deque

import numpy as np
import torch
from torch import nn


STEPS = 144
BACK = 30
FORWARD = 12
HORIZON = 25
TRAIN_START = 700000
VALIDATION_START = 900000
SEED_STRIDE = 1000
REFERENCE_TEST_SEED = 1314520
REFERENCE_STATIC_SEED = 326000
SEED_SPAN = STEPS - 1 + 143 - 1


def demand_seeds(train_days, validation_days):
    if not 1 <= train_days <= 15 or not 1 <= validation_days <= 15:
        raise ValueError('Train and validation day counts must be in [1, 15]')
    return ([TRAIN_START + day * SEED_STRIDE for day in range(train_days)],
            [VALIDATION_START + day * SEED_STRIDE for day in range(validation_days)])


def require_disjoint_seeds(reference, generated):
    # CityReal seeds its Poisson sampler with episode_seed + region + slot.
    for seed in generated:
        if seed < 0 or seed + SEED_SPAN > np.iinfo(np.uint32).max:
            raise ValueError(f'Invalid simulator seed {seed}')
        if any(abs(seed - other) <= SEED_SPAN for other in reference):
            raise ValueError(f'Simulator RNG seed range overlaps another split at {seed}')


def new_od_counts(env, od_index):
    counts = np.zeros(int(od_index.max()) + 1, dtype=np.float32)
    for node in env.nodes:
        for order in node.orders:
            if order.get_service_type() != -1 or order.get_begin_time() != env.city_time:
                continue
            od = od_index[order.get_begin_position_id(), order.get_end_position_id()]
            if od < 0:
                raise ValueError('Simulator emitted demand outside the known travel graph')
            counts[od] += 1
    if counts.sum() != sum(node.new_order for node in env.nodes):
        raise RuntimeError('Observed OD demand does not match simulator arrival counts')
    return counts


def historical_days(env, seeds, od_index):
    days = np.empty((len(seeds), STEPS, int(od_index.max()) + 1), dtype=np.float32)
    empty = [[] for _ in env.nodes]
    for day, seed in enumerate(seeds):
        env.reset_randomseed(seed)
        env.reset(mode='PPO2')
        for slot in range(STEPS):
            days[day, slot] = new_od_counts(env, od_index)
            if slot + 1 < STEPS:
                env.step(empty, generate_order=1, mode='PPO2')
    return days


def windows(days, day, slot):
    past = slot[:, None] + np.arange(1 - BACK, 1)
    future = slot[:, None] + np.arange(1, FORWARD + 1)
    history = days[day[:, None], past.clip(min=0)]
    history[past < 0] = 0
    return history, days[day[:, None], future.clip(max=STEPS - 1)], future < STEPS


class DemandLSTM(nn.Module):
    def __init__(self, od_count, width):
        super().__init__()
        self.projection = nn.Linear(od_count, width)
        self.encoder = nn.LSTM(width, width, batch_first=True)
        self.decoder = nn.LSTM(1, width, batch_first=True)
        self.readout = nn.Linear(width, od_count)

    def forward(self, history):
        _, state = self.encoder(self.projection(torch.log1p(history)))
        decoded, _ = self.decoder(history.new_zeros((len(history), FORWARD, 1)), state)
        return self.readout(decoded)


class CausalHistory:
    def __init__(self, od_count):
        self.observed = deque(maxlen=BACK)
        self.od_count = od_count

    @torch.inference_mode()
    def predict(self, model, new_counts):
        if new_counts.shape != (self.od_count,):
            raise ValueError('Expected one vector for the current slot')
        self.observed.append(new_counts.copy())
        history = np.zeros((1, BACK, self.od_count), dtype=np.float32)
        history[0, -len(self.observed):] = self.observed
        return model(torch.from_numpy(history)).exp()[0].numpy()


def integer_forecast(rates, origin):
    if not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError('Invalid LSTM demand rates')
    counts = np.floor(rates).astype(np.int64)
    fractions = rates - counts
    for group in np.split(np.arange(len(origin)), np.flatnonzero(np.diff(origin)) + 1):
        if len(group) == 0:
            continue
        extra = np.rint(fractions[:, group].sum(axis=1)).astype(int)
        rank = np.argsort(-fractions[:, group], axis=1, kind='stable')
        rows, positions = np.nonzero(np.arange(len(group)) < extra[:, None])
        counts[rows, group[rank[rows, positions]]] += 1
    return counts


@torch.inference_mode()
def forecast_validation(model, reference_days, held_out_days, origin, grid_num, batch_size):
    """Compare raw forecast rates and simple references on the same valid target cells."""
    names = ('lstm', 'persistence', 'train_slot_mean')
    scopes = ('all_grid_od', 'reachable_od', 'train_supported_od', 'positive_target_od',
              'region_outbound', 'city_total')
    totals = {name: {scope: np.zeros(5) for scope in scopes} for name in names}
    supported = np.any(reference_days > 0, axis=(0, 1))
    climatology = reference_days.mean(axis=0)
    starts = np.r_[0, np.flatnonzero(np.diff(origin)) + 1]
    if not np.array_equal(origin[starts], np.arange(grid_num)):
        raise ValueError('Forecast validation expects sorted OD pairs covering each origin')

    for start in range(0, len(held_out_days) * (STEPS - 1), batch_size):
        indices = np.arange(start, min(start + batch_size, len(held_out_days) * (STEPS - 1)))
        day, slot = np.divmod(indices, STEPS - 1)
        history, target, valid = windows(held_out_days, day, slot)
        truth = target[valid]
        positive = truth > 0
        target_slot = (slot[:, None] + np.arange(1, FORWARD + 1))[valid]
        forecasts = (model(torch.from_numpy(history)).exp().numpy()[valid],
                     history[np.nonzero(valid)[0], -1], climatology[target_slot])
        for name, predicted in zip(names, forecasts):
            if not np.isfinite(predicted).all():
                raise ValueError(f'Nonfinite values in {name} validation predictions')
            error = predicted - truth
            region_error = np.add.reduceat(error, starts, axis=1, dtype=np.float64)
            truth_region = np.add.reduceat(truth, starts, axis=1, dtype=np.float64)
            for scope, values, actual, denominator in (
                    ('all_grid_od', error, truth, len(truth) * grid_num**2),
                    ('reachable_od', error, truth, error.size),
                    ('train_supported_od', error[:, supported], truth[:, supported],
                     len(truth) * supported.sum()),
                    ('positive_target_od', error[positive], truth[positive], positive.sum()),
                    ('region_outbound', region_error, truth_region, region_error.size),
                    ('city_total', region_error.sum(axis=1), truth_region.sum(axis=1), len(truth))):
                totals[name][scope] += (denominator, np.abs(values).sum(dtype=np.float64),
                                        np.square(values).sum(dtype=np.float64),
                                        values.sum(dtype=np.float64), actual.sum(dtype=np.float64))

    results = {}
    for name, scope_totals in totals.items():
        results[name] = {}
        for scope, (count, absolute, square, signed, actual) in scope_totals.items():
            results[name][scope] = dict(samples=int(count), mae=float(absolute / count) if count else None,
                                        rmse=float(np.sqrt(square / count)) if count else None,
                                        bias=float(signed / count) if count else None,
                                        relative_bias=float(signed / actual) if actual else None)
    return dict(reachable_od=int(len(origin)), train_supported_od=int(supported.sum()), results=results)


def fit(train_days, validation_days, *, seed, width, epochs, batch_size, learning_rate,
        grid_num, log):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    od_count = train_days.shape[-1]
    model = DemandLSTM(od_count, width)
    with torch.no_grad():
        train_mean = train_days.mean(axis=(0, 1))
        model.readout.bias.copy_(torch.from_numpy(np.log(np.maximum(train_mean, 1e-4))))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed)
    best_state = None
    best_rmse = np.inf
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = train_steps = 0
        indices = rng.permutation(len(train_days) * (STEPS - 1))
        for start in range(0, len(indices), batch_size):
            day, slot = np.divmod(indices[start:start + batch_size], STEPS - 1)
            history, target, mask = windows(train_days, day, slot)
            logits = model(torch.from_numpy(history))[mask]
            loss = nn.functional.poisson_nll_loss(logits, torch.from_numpy(target[mask]))
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite demand forecast loss')
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            train_loss += loss.item() * len(logits)
            train_steps += len(logits)
        model.eval()
        abs_error = square_error = observed = 0
        with torch.inference_mode():
            for start in range(0, len(validation_days) * (STEPS - 1), batch_size):
                indices = np.arange(start, min(start + batch_size, len(validation_days) * (STEPS - 1)))
                day, slot = np.divmod(indices, STEPS - 1)
                history, target, mask = windows(validation_days, day, slot)
                error = model(torch.from_numpy(history))[mask].exp().numpy() - target[mask]
                abs_error += np.abs(error).sum(dtype=np.float64)
                square_error += np.square(error).sum(dtype=np.float64)
                observed += len(error) * grid_num**2
        mae, rmse = abs_error / observed, np.sqrt(square_error / observed)
        if not np.isfinite(rmse):
            raise RuntimeError('Nonfinite validation forecast error')
        line = (f'epoch={epoch} train_poisson_nll={train_loss / train_steps:.8f} '
                f'val_mae={mae:.8f} val_rmse={rmse:.8f}')
        print(line, flush=True)
        print(line, file=log, flush=True)
        if rmse < best_rmse:
            best_rmse = rmse
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
            best_metrics = dict(epoch=epoch, mae=float(mae), rmse=float(rmse))
    return best_state, best_metrics
