"""Synthetic, training-free audit of CoopRide's released meta-gradient path."""

from copy import deepcopy
import os
from pathlib import Path
import sys

# The repository's Windows Torch/SciPy combination loads two Intel OpenMP
# runtimes when the DGCN sparse supports are exercised. Limit the workaround
# to this synthetic diagnostic process; production code is untouched.
if sys.platform == "win32":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import algo.utils.layers as graph_layers
from algo.MAPPO import Actor, Critic, PPO


def _selected_binary_probability(theta, features, actions):
    probability = torch.sigmoid(features @ theta)
    return torch.where(actions.bool(), probability, 1.0 - probability)


def _gradient_comparison(reference, estimate):
    difference = estimate - reference
    absolute_error = torch.linalg.vector_norm(difference).item()
    reference_norm = torch.linalg.vector_norm(reference).item()
    relative_error = absolute_error / max(reference_norm, torch.finfo(reference.dtype).eps)
    cosine = torch.nn.functional.cosine_similarity(reference, estimate, dim=0).item()
    sign_agreement = (torch.sign(reference) == torch.sign(estimate)).double().mean().item()
    return absolute_error, relative_error, cosine, sign_agreement


def tiny_differentiable_reference():
    """Compare the released factorization with an exact one-step meta-gradient."""
    dtype = torch.float64
    actor_step_size = 0.07
    theta = torch.tensor([0.15, -0.20], dtype=dtype, requires_grad=True)
    phi = torch.tensor([0.25, -0.35], dtype=dtype, requires_grad=True)
    features = torch.tensor(
        [[1.2, -0.7], [-0.3, 1.1], [0.8, 0.4]], dtype=dtype
    )
    actions = torch.tensor([1.0, 0.0, 1.0], dtype=dtype)
    cooperative_features = torch.tensor(
        [[1.0, -0.4], [-0.6, 1.2], [0.7, 0.5]], dtype=dtype
    )
    cooperative_base = torch.tensor([0.2, -0.1, 0.3], dtype=dtype)
    global_advantage = torch.tensor([1.1, -0.8, 0.5], dtype=dtype)

    old_probability = _selected_binary_probability(theta, features, actions).detach()
    ratio = _selected_binary_probability(theta, features, actions) / old_probability
    cooperative_advantage = cooperative_base + cooperative_features @ phi
    inner_loss = -(ratio * cooperative_advantage).mean()
    inner_gradient = torch.autograd.grad(inner_loss, theta, create_graph=True)[0]
    theta_prime = theta - actor_step_size * inner_gradient
    global_loss = -(
        _selected_binary_probability(theta_prime, features, actions)
        / old_probability
        * global_advantage
    ).mean()

    exact_gradient = torch.autograd.grad(global_loss, phi, retain_graph=True)[0]
    global_gradient = torch.autograd.grad(global_loss, theta_prime, retain_graph=True)[0]
    mean_score_gradient = torch.autograd.grad(ratio.mean(), theta, retain_graph=True)[0]
    released_coefficient = (global_gradient.detach() * mean_score_gradient).sum().detach()
    released_loss = released_coefficient * cooperative_advantage.mean()
    released_gradient = torch.autograd.grad(released_loss, phi, retain_graph=True)[0]

    # theta' = theta - alpha * grad(L_inner), hence the required minus sign.
    paper_chain_loss = -actor_step_size * (
        global_gradient.detach() * inner_gradient
    ).sum()
    paper_chain_gradient = torch.autograd.grad(paper_chain_loss, phi)[0]

    released_metrics = _gradient_comparison(exact_gradient, released_gradient)
    paper_metrics = _gradient_comparison(exact_gradient, paper_chain_gradient)
    return {
        "exact": exact_gradient.detach(),
        "released": released_gradient.detach(),
        "paper_chain": paper_chain_gradient.detach(),
        "released_metrics": released_metrics,
        "paper_metrics": paper_metrics,
        "actor_step_size": actor_step_size,
    }


def factorization_counterexample(permuted=False):
    """Two samples with E[score]=0 but E[score*dA/dPhi] nonzero."""
    dtype = torch.float64
    actor_step_size = 0.07
    theta = torch.tensor(0.0, dtype=dtype, requires_grad=True)
    phi = torch.tensor(0.3, dtype=dtype, requires_grad=True)
    actions = torch.tensor([1.0, 0.0], dtype=dtype)
    cooperative_slope = torch.tensor([1.0, -1.0], dtype=dtype)
    if permuted:
        cooperative_slope = cooperative_slope.flip(0)

    probability = torch.sigmoid(theta).repeat(2)
    selected_probability = torch.where(actions.bool(), probability, 1.0 - probability)
    ratio = selected_probability / torch.tensor([0.5, 0.5], dtype=dtype)
    cooperative_advantage = cooperative_slope * phi
    inner_loss = -(ratio * cooperative_advantage).mean()
    inner_gradient = torch.autograd.grad(inner_loss, theta, create_graph=True)[0]
    theta_prime = theta - actor_step_size * inner_gradient

    # A linear outer loss makes its theta' derivative exactly one and isolates
    # the mixed derivative that equations 12-15 require.
    global_loss = theta_prime
    exact_gradient = torch.autograd.grad(global_loss, phi, retain_graph=True)[0]
    global_gradient = torch.autograd.grad(global_loss, theta_prime, retain_graph=True)[0]
    mean_score_gradient = torch.autograd.grad(ratio.mean(), theta, retain_graph=True)[0]
    released_loss = (
        global_gradient * mean_score_gradient
    ).detach() * cooperative_advantage.mean()
    released_gradient = torch.autograd.grad(released_loss, phi, retain_graph=True)[0]
    paper_chain_loss = -actor_step_size * global_gradient.detach() * inner_gradient
    paper_chain_gradient = torch.autograd.grad(paper_chain_loss, phi)[0]
    return exact_gradient.detach(), released_gradient.detach(), paper_chain_gradient.detach()


def grad_norm(parameters):
    grads = [parameter.grad.reshape(-1) for parameter in parameters if parameter.grad is not None]
    if not grads:
        return 0.0
    return torch.linalg.vector_norm(torch.cat(grads)).item()


def flattened_gradient(parameters):
    return torch.cat(
        [
            parameter.grad.detach().reshape(-1)
            for parameter in parameters
            if parameter.grad is not None
        ]
    )


def run_repo_meta_mode(probe, data, mode):
    probe.meta_gradient_mode = mode
    probe.critic.zero_grad()
    probe.actor_old.zero_grad()
    probe.actor_new.zero_grad()
    loss = PPO.compute_loss_phi(probe, data)
    loss.backward()
    phi_gradient = flattened_gradient(probe.critic.Phi_layer.parameters()).clone()
    return {
        "loss": loss.detach().item(),
        "phi_gradient": phi_gradient,
        "phi_grad_norm": torch.linalg.vector_norm(phi_gradient).item(),
        "phi_grad_finite": torch.isfinite(phi_gradient).all().item(),
        "gnn_grad_norm": grad_norm(probe.critic.state_layer.gnn_layer.parameters()),
        "loss_requires_grad": loss.requires_grad,
        "actor_old_grad_norm": grad_norm(probe.actor_old.parameters()),
        "actor_new_grad_norm": grad_norm(probe.actor_new.parameters()),
    }


def parameter_delta(first, second):
    differences = [
        (right.detach() - left.detach()).reshape(-1)
        for left, right in zip(first.parameters(), second.parameters())
    ]
    return torch.linalg.vector_norm(torch.cat(differences)).item()


def build_actor(adjacency):
    return Actor(
        grid_dim=3,
        time_dim=4,
        embedding_dim=8,
        state_contin_dim=2,
        order_contin_dim=2,
        use_DGCN=True,
        adj=adjacency,
        state_emb_choose=2,
    )


def build_critic(adjacency):
    return Critic(
        grid_dim=3,
        time_dim=4,
        embedding_dim=8,
        state_contin_dim=2,
        order_contin_dim=2,
        use_DGCN=True,
        adj=adjacency,
        state_emb_choose=2,
        meta_scope=2,
        meta_choose=4,
    )


def selected_probabilities(actor, state, order, order_mask, action):
    with torch.no_grad():
        probabilities, _ = actor.multi_mask_forward(state, order, order_mask)
        return torch.gather(probabilities, -1, action[..., None]).squeeze(-1)


def emulate_released_actor_step(probe, actor_old, actor_data):
    actor_new = deepcopy(actor_old)
    probe.actor = actor_new
    optimizer = torch.optim.Adam(actor_new.parameters(), lr=1e-3, eps=1e-5)
    optimizer.zero_grad()
    loss, _ = PPO.compute_loss_actor(probe, actor_data)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(actor_new.parameters(), 10.0)
    optimizer.step()
    optimizer.zero_grad()
    return actor_new


def main():
    torch.manual_seed(7)
    # The released graph layer stores sparse supports on a module-level CUDA
    # device. The probe redirects only that construction to CPU; no source is
    # changed and the same DGCN operations and parameters are exercised.
    graph_layers.device = torch.device("cpu")

    reference = tiny_differentiable_reference()
    released_absolute, released_relative, released_cosine, released_sign = (
        reference["released_metrics"]
    )
    paper_absolute, paper_relative, paper_cosine, _ = reference["paper_metrics"]
    counter_exact, counter_released, counter_paper = factorization_counterexample()
    permuted_exact, permuted_released, permuted_paper = factorization_counterexample(
        permuted=True
    )
    counterexample_pass = (
        abs(counter_released.item()) <= 1e-12
        and abs(counter_exact.item()) > 1e-6
    )
    paper_reference_pass = paper_cosine >= 0.999 and paper_relative <= 1e-10
    released_permutation_delta = abs(
        counter_released.item() - permuted_released.item()
    )
    paper_permutation_delta = abs(counter_paper.item() - permuted_paper.item())
    sample_coupling_pass = (
        released_permutation_delta <= 1e-12 and paper_permutation_delta > 1e-6
    )
    mismatch_confirmed = counterexample_pass or (
        released_relative > 1e-3 or released_cosine < 0.999
    )

    print(
        "REFERENCE_META_GRAD="
        + str([float(value) for value in reference["exact"]])
    )
    print(
        "RELEASED_META_GRAD="
        + str([float(value) for value in reference["released"]])
    )
    print(f"ABS_ERROR={released_absolute:.12g}")
    print(f"REL_ERROR={released_relative:.12g}")
    print(f"COSINE_SIMILARITY={released_cosine:.12g}")
    print(f"SIGN_AGREEMENT={released_sign:.12g}")
    print(f"COUNTEREXAMPLE_EXACT_META_GRAD={counter_exact.item():.12g}")
    print(f"COUNTEREXAMPLE_RELEASED_META_GRAD={counter_released.item():.12g}")
    print(
        "FACTORIZATION_COUNTEREXAMPLE="
        + ("PASS" if counterexample_pass else "FAIL")
    )
    print(f"PAPER_CHAIN_META_GRAD={reference['paper_chain'].tolist()}")
    print(f"PAPER_CHAIN_ABS_ERROR={paper_absolute:.12g}")
    print(f"PAPER_CHAIN_REL_ERROR={paper_relative:.12g}")
    print(f"PAPER_CHAIN_COSINE_SIMILARITY={paper_cosine:.12g}")
    print(
        "PAPER_CHAIN_REFERENCE_MATCH="
        + ("PASS" if paper_reference_pass else "FAIL")
    )
    print(f"RELEASED_PERMUTATION_DELTA={released_permutation_delta:.12g}")
    print(f"PAPER_CHAIN_PERMUTATION_DELTA={paper_permutation_delta:.12g}")
    print(f"SAMPLE_COUPLING_TEST={'PASS' if sample_coupling_pass else 'FAIL'}")
    print(
        "META_ESTIMATOR_MISMATCH_CONFIRMED="
        + ("YES" if mismatch_confirmed else "NO")
    )

    adjacency = torch.tensor(
        [[1.0, 2.0, 0.5], [1.5, 1.0, 2.5], [0.25, 1.0, 1.0]],
        dtype=torch.float32,
    )
    actor_old = build_actor(adjacency)
    critic = build_critic(adjacency)

    batch_size, agent_num, order_num = 4, 3, 3
    state = torch.tensor(
        [
            [[0, 0, 0.2, 1.0], [0, 1, 0.5, 0.4], [0, 2, 1.0, 0.1]],
            [[1, 0, 0.3, 0.8], [1, 1, 0.7, 0.2], [1, 2, 0.9, 0.6]],
            [[2, 0, 0.8, 0.3], [2, 1, 0.1, 0.9], [2, 2, 0.4, 0.7]],
            [[3, 0, 0.6, 0.5], [3, 1, 0.2, 0.8], [3, 2, 0.7, 0.4]],
        ],
        dtype=torch.float32,
    )
    order = torch.tensor(
        [
            [
                [[0, 0, 0.0, 0.1], [0, 1, 0.5, 0.2], [0, 2, 0.9, 0.4]],
                [[1, 1, 0.1, 0.3], [1, 2, 0.6, 0.7], [1, 0, 0.8, 0.2]],
                [[2, 2, 0.2, 0.5], [2, 0, 0.4, 0.9], [2, 1, 0.7, 0.3]],
            ]
        ],
        dtype=torch.float32,
    ).repeat(batch_size, 1, 1, 1)
    order = order + torch.arange(batch_size, dtype=torch.float32)[:, None, None, None] * 0.01
    order_mask = torch.ones((batch_size, agent_num, order_num, order_num), dtype=torch.bool)
    action_mask = torch.ones((batch_size, agent_num, order_num), dtype=torch.bool)
    agent_mask = torch.ones((batch_size, agent_num), dtype=torch.bool)
    entropy_mask = torch.ones((batch_size, agent_num, order_num), dtype=torch.bool)
    action = torch.tensor(
        [
            [[0, 1, 2], [1, 2, 0], [2, 0, 1]],
            [[1, 0, 2], [2, 1, 0], [0, 2, 1]],
            [[2, 1, 0], [0, 2, 1], [1, 0, 2]],
            [[0, 2, 1], [1, 0, 2], [2, 1, 0]],
        ],
        dtype=torch.long,
    )
    old_probability = selected_probabilities(actor_old, state, order, order_mask, action)
    local_advantage = torch.tensor(
        [
            [[-1.2, 0.4, 1.8], [0.7, -0.5, 1.1], [1.5, 0.2, -0.9]],
            [[0.3, 1.4, -0.8], [-1.1, 0.6, 1.7], [0.8, -1.3, 0.5]],
            [[1.2, -0.4, 0.9], [0.2, 1.6, -1.0], [-0.7, 0.8, 1.3]],
            [[-0.5, 1.1, 0.6], [1.4, -0.2, 0.3], [0.9, 1.2, -1.4]],
        ],
        dtype=torch.float32,
    )
    global_advantage = torch.tensor([[-1.5], [0.4], [1.2], [0.8]], dtype=torch.float32)

    probe = object.__new__(PPO)
    probe.actor = actor_old
    probe.actor_old = actor_old
    probe.critic = critic
    probe.adj = adjacency
    probe.meta_choose = 4
    probe.neighbor_num = torch.ones((1, agent_num, 3))
    probe.clip = True
    probe.clip_ratio = 0.2
    probe.adv_normal = True
    probe.grad_multi = "mean"
    probe.ent_factor = 0.005
    probe.use_auxi = False
    probe.use_regularize = "None"
    probe.use_fake_auxi = 0
    probe.actor_lr = 1e-3

    with torch.no_grad():
        phi = critic.get_phi(state)
        cooperative_advantage = (local_advantage * phi).sum(-1)
        cooperative_mean = cooperative_advantage.mean()
        cooperative_std = cooperative_advantage.std()
        normalized_cooperative_advantage = (
            (cooperative_advantage - cooperative_mean) / cooperative_std
        )[..., None]

    actor_data = {
        "state": state,
        "next_state": state,
        "order": order,
        "action": action,
        "advantage": normalized_cooperative_advantage,
        "oldp": old_probability,
        "mask_order": order_mask,
        "mask_action": action_mask,
        "mask_agent": agent_mask,
        "mask_entropy": entropy_mask,
        "state_rnn": torch.zeros((batch_size, agent_num, 8)),
    }
    actor_new = emulate_released_actor_step(probe, actor_old, actor_data)
    probe.actor_new = actor_new

    meta_data = {
        "state_actor": state,
        "state_critic": state,
        "order": order,
        "action": action,
        "adv_global": global_advantage,
        "adv_local": local_advantage,
        "adv_coop_mean": cooperative_mean,
        "adv_coop_std": cooperative_std,
        "oldp": old_probability,
        "mask_order": order_mask,
        "mask_action": action_mask,
        "mask_agent": agent_mask,
    }

    released_result = run_repo_meta_mode(probe, meta_data, "released")
    paper_result = run_repo_meta_mode(probe, meta_data, "paper_chain")
    meta_loss_value = released_result["loss"]
    phi_grad = released_result["phi_grad_norm"]
    gnn_grad = released_result["gnn_grad_norm"]
    actor_old_stored_grad = released_result["actor_old_grad_norm"]
    actor_new_stored_grad = released_result["actor_new_grad_norm"]

    prechange_phi_gradient = torch.tensor(
        [
            1.9361066279088845e-06, 5.339344625099329e-06,
            -5.217687885306077e-06, 6.087844667490572e-06,
            -8.585478212808084e-07, 2.9155844458728097e-06,
            -2.4082154936877487e-07, -2.468596221660846e-06,
            -3.7740321090495854e-07, -7.0421365307993256e-06,
            9.841405699262396e-06, -9.460129149374552e-06,
            1.3106117648931104e-06, -7.179328349593561e-07,
            -8.600501359978807e-07, 2.462900056343642e-06,
            -1.5587033885822166e-06, 1.70278872246854e-06,
            -4.623720542440424e-06, 3.3722826628945768e-06,
            -4.520638015037548e-07, -2.1976557036396116e-06,
            1.1008716001015273e-06, 5.696318083892038e-09,
            3.336293957545422e-06, -5.872969268239103e-06,
            2.536668034736067e-06,
        ],
        dtype=torch.float32,
    )
    released_mode_parity = (
        abs(released_result["loss"] - 2.74647860878e-12) <= 1e-6
        and torch.allclose(
            released_result["phi_gradient"], prechange_phi_gradient,
            atol=1e-6, rtol=1e-5
        )
    )
    meta_grad_cosine = torch.nn.functional.cosine_similarity(
        released_result["phi_gradient"], paper_result["phi_gradient"], dim=0
    ).item()
    meta_grad_norm_ratio = paper_result["phi_grad_norm"] / max(
        released_result["phi_grad_norm"], torch.finfo(torch.float32).eps
    )
    fresh_phi = critic.get_phi(state)
    paper_phi_dependency = (
        all(parameter.requires_grad for parameter in critic.Phi_layer.parameters())
        and fresh_phi.requires_grad
        and paper_result["loss_requires_grad"]
        and paper_result["phi_grad_finite"]
        and paper_result["phi_grad_norm"] > 0
    )

    original_critic = deepcopy(critic)
    with torch.no_grad():
        critic.Phi_layer.weight[0, 0].add_(0.05)
        critic.Phi_layer.bias[0].add_(0.02)
        perturbed_phi = critic.get_phi(state)
        perturbed_cooperative_advantage = (local_advantage * perturbed_phi).sum(-1)
        perturbed_actor_data = dict(actor_data)
        perturbed_actor_data["advantage"] = (
            (perturbed_cooperative_advantage - perturbed_cooperative_advantage.mean())
            / perturbed_cooperative_advantage.std()
        )[..., None]

    perturbed_actor = emulate_released_actor_step(probe, actor_old, perturbed_actor_data)
    probe.actor_new = perturbed_actor
    probe.meta_gradient_mode = "released"
    perturbed_loss = PPO.compute_loss_phi(probe, meta_data).item()

    actor_change = parameter_delta(actor_new, perturbed_actor)
    phi_change = torch.max(torch.abs(phi - perturbed_phi)).item()
    loss_change = abs(meta_loss_value - perturbed_loss)

    actor_optimizer_ids = {id(parameter) for parameter in actor_old.parameters()}
    critic_local_ids = {
        id(parameter)
        for parameter in list(original_critic.state_layer.parameters())
        + list(original_critic.local_value_layer.parameters())
    }
    meta_ids = {id(parameter) for parameter in original_critic.Phi_layer.parameters()}
    global_ids = {
        id(parameter)
        for parameter in list(original_critic.global_fc_layer.parameters())
        + list(original_critic.global_value_layer.parameters())
    }
    optimizer_sets = [actor_optimizer_ids, critic_local_ids, meta_ids, global_ids]
    overlap_count = sum(
        len(optimizer_sets[left] & optimizer_sets[right])
        for left in range(len(optimizer_sets))
        for right in range(left + 1, len(optimizer_sets))
    )

    finite = all(
        torch.isfinite(torch.tensor(value))
        for value in (
            meta_loss_value,
            phi_grad,
            gnn_grad,
            actor_change,
            phi_change,
            loss_change,
        )
    )
    passed = (
        mismatch_confirmed
        and counterexample_pass
        and paper_reference_pass
        and sample_coupling_pass
        and released_mode_parity
        and paper_phi_dependency
        and phi_grad > 0
        and gnn_grad > 0
        and phi_change > 0
        and actor_change > 0
        and loss_change > 0
        and finite
    )

    print("SYNTHETIC_ONLY=YES")
    print("FORMAL_TRAINING=NO")
    print(f"WINDOWS_OPENMP_WORKAROUND={'ENABLED' if sys.platform == 'win32' else 'NOT_NEEDED'}")
    print(f"STATE_SHAPE={tuple(state.shape)}")
    print(f"PHI_SHAPE={tuple(phi.shape)}")
    print(f"PHI_SUM_MAX_ERROR={torch.max(torch.abs(phi.sum(-1) - 1)).item():.12g}")
    print(f"META_LOSS={meta_loss_value:.12g}")
    print(f"PHI_GRAD_NORM={phi_grad:.12g}")
    print(f"CRITIC_GNN_GRAD_NORM={gnn_grad:.12g}")
    print(f"RELEASED_LOSS_PHI={released_result['loss']:.12g}")
    print(f"RELEASED_PHI_GRAD_NORM={released_result['phi_grad_norm']:.12g}")
    print(f"RELEASED_PHI_GRAD_FINITE={'PASS' if released_result['phi_grad_finite'] else 'FAIL'}")
    print(f"PAPER_CHAIN_LOSS_PHI={paper_result['loss']:.12g}")
    print(f"PAPER_CHAIN_PHI_GRAD_NORM={paper_result['phi_grad_norm']:.12g}")
    print(f"PAPER_CHAIN_PHI_GRAD_FINITE={'PASS' if paper_result['phi_grad_finite'] else 'FAIL'}")
    print(f"PAPER_CHAIN_CRITIC_GNN_GRAD_NORM={paper_result['gnn_grad_norm']:.12g}")
    print(f"META_GRAD_COSINE={meta_grad_cosine:.12g}")
    print(f"META_GRAD_NORM_RATIO={meta_grad_norm_ratio:.12g}")
    print(f"META_INNER_STEP_SCALE={probe.actor_lr:.12g}/actor_lr")
    print("META_INNER_STEP_SCALE_CLASSIFICATION=PAPER_FORMULA_APPROXIMATION")
    print(f"RELEASED_MODE_PARITY={'PASS' if released_mode_parity else 'FAIL'}")
    print(f"PAPER_CHAIN_PHI_DEPENDENCY={'PASS' if paper_phi_dependency else 'FAIL'}")
    print(f"ACTOR_OLD_STORED_GRAD_NORM={actor_old_stored_grad:.12g}")
    print(f"ACTOR_NEW_STORED_GRAD_NORM={actor_new_stored_grad:.12g}")
    print(f"PHI_PERTURBATION_OUTPUT_MAX_DELTA={phi_change:.12g}")
    print(f"PHI_PERTURBATION_ACTOR_PARAM_DELTA={actor_change:.12g}")
    print(f"PHI_PERTURBATION_META_LOSS_DELTA={loss_change:.12g}")
    print(f"OPTIMIZER_PARAMETER_OVERLAP_COUNT={overlap_count}")
    print(f"PHI_META_GRAD_NONZERO={'PASS' if passed else 'FAIL'}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
