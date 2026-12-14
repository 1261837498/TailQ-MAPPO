import numpy as np
import pickle 
import sys 
import json
import hashlib
from pathlib import Path
sys.path.append('../')
from simulator.envs import *

CHENGDU121_PREPROCESSING = 'legacy_didi121_seed0_v1'
CHENGDU121_PRICE_PROTOCOLS = {
    'legacy_gaussian': 'legacy_gaussian_v1',
    'tits_time_duration': 'tits_time_duration_service_steps_v1',
}


def resolve_chengdu_price_model(requested, test=False, model_dir=None):
    if not test:
        return requested or 'tits_time_duration'
    checkpoint = Path(model_dir).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = Path(__file__).resolve().parents[1] / checkpoint
    path = checkpoint.resolve().parent / 'args.json'
    if not path.is_file():
        raise ValueError('Chengdu evaluation requires checkpoint-side args.json for the price protocol')
    training = json.loads(path.read_text(encoding='utf-8'))
    saved = training.get('chengdu_price_model', 'legacy_gaussian')
    protocol = training.get('city_price_protocol', 'legacy_gaussian_v1')
    if saved not in CHENGDU121_PRICE_PROTOCOLS or protocol != CHENGDU121_PRICE_PROTOCOLS[saved]:
        raise ValueError('Unknown or inconsistent checkpoint price protocol')
    if requested is not None and requested != saved:
        raise ValueError('Requested Chengdu price model differs from checkpoint training; retraining is required')
    return saved


def _process_didi121_order(order_param, neighbor):
    M, N = 11, 11
    np.random.seed(0)
    # 减小order param 数量
    commute1 = order_param.astype(np.float32)
    commute1[(neighbor==0)] = 0
    index = commute1>=3
    commute1[index] = (commute1[index]-3)*0.2+3
    index = commute1>=2
    commute1 = np.round(commute1/2+0.1)
    commute1[neighbor==100]=0
    random_delete = np.random.randint(0,3,(commute1.shape))
    random_delete[commute1.sum(-1).sum(-1)<3000] = 0
    commute1 = commute1-random_delete
    commute1[commute1<0] = 0
    # 添加与邻居相关的随机数据
    random_grid_num = np.random.randint(1,6,M*N)
    random_prob = np.zeros((M*N,M*N))
    prob_list = [0.05,0.2,0.4,0.15,0.1,0.05,0.05]
    for k in range(7):
        index= neighbor==k
        random_prob+= prob_list[k]/np.sum(index,axis=-1,keepdims=True)*index
    random_add = np.zeros(commute1.shape)
    for i in range(M*N):
        sample = np.random.choice(M*N,size = (random_grid_num[i],commute1.shape[-1]),replace=True, p=random_prob[i])    
        for t in range(commute1.shape[-1]):
            random_add[i,sample[:,t],t] = 1
    commute1+=random_add
    # 删除数量多的
    random_delete = np.random.randint(0,2,(commute1.shape))
    #random_delete[random_delete<=1] = 0
    index = commute1.sum(1)<=25
    random_delete = random_delete.swapaxes(1,2)
    random_delete[index] = 0
    random_delete = random_delete.swapaxes(1,2)
    commute1 = commute1-random_delete
    commute1[commute1<0] = 0
    # 全部删除一点点
    random_delete = np.random.randint(0,5,(commute1.shape))
    random_delete[random_delete<=3] = 0
    random_delete[random_delete>3] = 1
    commute1 = commute1-random_delete
    commute1[commute1<0] = 0
    order_param = commute1.astype(np.int32)
    # 初始化司机数量
    return order_param


def load_envs_DiDi121(driver_num=2000):
    with open('../data/DiDi/DiDi_day1_grid121.pkl', 'rb') as handle:
        data_param = pickle.load(handle) 
    dura_param = data_param['duration'] # 每
    price_param = data_param['price']   # 每级邻居的价格    第0级表示自己网格 0~l_max
    neighbor = data_param['neighbor']    # neighbor>=100 表示不可达的订单
    order_param = data_param['order']   # shape=(11,11,144)  表示 (出发地，目的地，出发时间)
    l_max = 6   # 最大通勤跨邻居数
    M,N = 11,11
    price_param[:,1]/=2     # 减小订单的方差
    order_param = _process_didi121_order(order_param, neighbor)
    driver_param=np.zeros(M*N,dtype=np.int32)+1
    order_num = np.sum(np.sum(order_param, axis=1), axis=1)
    driver_param[order_num>=100]= driver_param[order_num>=100]+3
    driver_param[order_num>=400]= driver_param[order_num>=400]+3
    driver_param[order_num>=800]= driver_param[order_num>=800]+3
    driver_param = driver_param*driver_num/np.sum(driver_param)
    driver_param = driver_param.astype(np.int32)
    random_add = np.random.choice(M*N, driver_num-np.sum(driver_param), replace = True)
    for dri in random_add:
        driver_param[dri] += 1
    # 统计数量特别多的网格id
    large_grid_dist={i:0 for i in range(121)}
    a= np.sum(order_param, axis=1)
    for i in range(144):
        b = np.where(a[:,i]>=100)[0]
        for n in b:
            large_grid_dist[n]+=1
    large_grid=[]
    for k,v in large_grid_dist.items():
        if v>0:
            large_grid.append(k)
    print('订单数量: {} , 司机数量: {}'.format( np.sum(order_num), np.sum(driver_param)))

    # 处理为envs的参数
    mapped_matrix_int = np.arange(M*N)
    mapped_matrix_int=np.reshape(mapped_matrix_int,(M,N))
    order_num = np.sum(order_param, axis=1)
    order_num_dict = []
    for t in range(144):
        order_num_dict.append( {i:[order_num[i,t]] for i in range(M*N)} )
    idle_driver_location_mat = np.zeros((144, M*N))
    for t in range(144):
        idle_driver_location_mat[t] = driver_param
    order_time = [0.2, 0.2, 0.15,       # 没用
                  0.15, 0.1, 0.1,
                  0.05, 0.04, 0.01]
    n_side = 6
    order_real = []
    onoff_driver_location_mat=[]
    env = CityReal(mapped_matrix_int, order_num_dict, [], idle_driver_location_mat,
                   order_time, price_param, l_max, M, N, n_side, 144, 1, np.array(order_real),
                   np.array(onoff_driver_location_mat), neighbor_dis = neighbor , order_param=order_param ,fleet_help=False)
    return env, M, N, None, M*N



def load_envs_NYU143(driver_num=2000):
    data_dir = Path(__file__).resolve().parents[1] / 'data'
    data_path = data_dir / 'NYU' / 'NYU_grid143.pkl'
    if not data_path.exists():
        data_path = data_dir / 'NYU_grid143.pkl'
    with data_path.open('rb') as handle:
        data_param = pickle.load(handle) 
    price_param = data_param['price']   # 每级邻居的价格    第0级表示自己网格 0~l_max
    neighbor = data_param['neighbor']    # neighbor>=100 表示不可达的订单
    order_param = data_param['order']   # shape=(11,11,144)  表示 (出发地，目的地，出发时间)
    M,N = data_param['shape']
    l_max = 6   # 最大通勤跨邻居数
    # 减小order param 数量
    np.random.seed(0)
    commute1 = order_param.astype(np.float32)
    commute1[(neighbor==0)] = 0
    index = commute1>=3
    commute1[index] = (commute1[index]-3)*0.2+3
    index = commute1>=2
    commute1 = np.round(commute1/2+0.1)
    commute1[neighbor==100]=0
    random_delete = np.random.randint(0,3,(commute1.shape))
    random_delete[commute1.sum(-1).sum(-1)<3000] = 0
    commute1 = commute1-random_delete
    commute1[commute1<0] = 0
    random_delete = np.random.randint(0,2,(commute1.shape[1],commute1.shape[2]))
    commute1[68]-=random_delete
    commute1[commute1<0] = 0
    # 添加与邻居相关的随机数据
    random_grid_num = np.random.randint(1,6,M*N)
    random_prob = np.zeros((M*N,M*N))
    prob_list = [0.05,0.2,0.4,0.15,0.1,0.05,0.05]
    for k in range(7):
        index= neighbor==k
        random_prob+= prob_list[k]/np.sum(index,axis=-1,keepdims=True)*index
    random_add = np.zeros(commute1.shape)
    for i in range(M*N):
        sample = np.random.choice(M*N,size = (random_grid_num[i],commute1.shape[-1]),replace=True, p=random_prob[i])    
        for t in range(commute1.shape[-1]):
            random_add[i,sample[:,t],t] = 1
    commute1+=random_add
    # 删除数量多的
    random_delete = np.random.randint(0,2,(commute1.shape))
    #random_delete[random_delete<=1] = 0
    index = commute1.sum(1)<=25
    random_delete = random_delete.swapaxes(1,2)
    random_delete[index] = 0
    random_delete = random_delete.swapaxes(1,2)
    commute1 = commute1-random_delete
    commute1[commute1<0] = 0
    # 全部删除一点点
    random_delete = np.random.randint(0,5,(commute1.shape))
    random_delete[random_delete<=3] = 0
    random_delete[random_delete>3] = 1
    commute1 = commute1-random_delete
    commute1[commute1<0] = 0
    order_param = commute1.astype(np.int32)
    # 初始化司机数量
    driver_param=np.ones(M*N,dtype=np.int32)
    driver_param = driver_param*driver_num/np.sum(driver_param)
    driver_param = driver_param.astype(np.int32)
    random_add = np.random.choice(M*N, driver_num-np.sum(driver_param), replace = True)
    for dri in random_add:
        driver_param[dri] += 1
    # 统计数量特别多的网格id
    large_grid_dist={i:0 for i in range(121)}
    a= np.sum(order_param, axis=1)
    for i in range(144):
        b = np.where(a[:,i]>=100)[0]
        for n in b:
            large_grid_dist[n]+=1
    large_grid=[]
    for k,v in large_grid_dist.items():
        if v>0:
            large_grid.append(k)
    order_num = order_param.sum()
    print('订单数量: {} , 司机数量: {}'.format( np.sum(order_num), np.sum(driver_param)))

    # 处理为envs的参数
    mapped_matrix_int = np.arange(M*N)
    mapped_matrix_int=np.reshape(mapped_matrix_int,(M,N))
    order_num = np.sum(order_param, axis=1)
    order_num_dict = []
    for t in range(144):
        order_num_dict.append( {i:[order_num[i,t]] for i in range(M*N)} )
    idle_driver_location_mat = np.zeros((144, M*N))
    for t in range(144):
        idle_driver_location_mat[t] = driver_param
    order_time = [0.2, 0.2, 0.15,       # 没用
                  0.15, 0.1, 0.1,
                  0.05, 0.04, 0.01]
    n_side = 6
    order_real = []
    onoff_driver_location_mat=[]
    env = CityReal(mapped_matrix_int, order_num_dict, [], idle_driver_location_mat,
                   order_time, price_param, l_max, M, N, n_side, 144, 1, np.array(order_real),
                   np.array(onoff_driver_location_mat), neighbor_dis = neighbor , order_param=order_param ,fleet_help=False)
    return env, M, N, None, M*N



def load_envs_chengdu121(test=False, driver_num=1500, price_model='legacy_gaussian'):
    if price_model not in CHENGDU121_PRICE_PROTOCOLS:
        raise ValueError('Unknown Chengdu price model: {}'.format(price_model))
    data_dir = Path(__file__).resolve().parents[1] / 'data' / 'chengdu121'
    metadata = json.loads((data_dir / 'metadata.json').read_text(encoding='utf-8'))
    if metadata['schema'] != 'chengdu121_approximate_coopride_v1' or metadata['shape'] != [11, 11]:
        raise ValueError('Expected the approved Chengdu121 approximate dataset')
    if driver_num < 1:
        raise ValueError('driver_num must be positive')
    parameters = {}
    for split in ('train', 'test') if test else ('train',):
        path = data_dir / metadata['files'][split]['name']
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != metadata['files'][split]['sha256']:
            raise ValueError('Chengdu dataset checksum mismatch: {}'.format(path))
        item = pickle.loads(payload)
        if (item['metadata']['schema'] != metadata['schema']
                or item['metadata']['city'] != 'chengdu' or item['metadata']['split'] != split
                or item['metadata']['order_stage'] != 'before_legacy_DiDi121_preprocessing'
                or item['metadata']['apply_legacy_preprocessing_once'] is not True
                or tuple(item['shape']) != (11, 11) or item['order'].shape != (121, 121, 144)
                or item['neighbor'].shape != (121, 121) or item['price'].shape != (20, 2)
                or item['duration'].shape != (20,)
                or not np.isfinite(item['order']).all() or (item['order'] < 0).any()
                or not np.isfinite(item['neighbor']).all()
                or not np.isin(item['neighbor'], list(range(9)) + [100]).all()
                or not np.array_equal(item['neighbor'], item['neighbor'].T)
                or np.diag(item['neighbor']).any()
                or item['order'][item['neighbor'] == 100].any()
                or not np.isfinite(item['price']).all() or (item['price'][:, 0] <= 0).any()
                or (item['price'][:, 1] < 0).any()
                or not np.isfinite(item['duration']).all()):
            raise ValueError('Invalid raw Chengdu121 dataset: {}'.format(path))
        parameters[split] = item
    training = parameters['train']
    selected = parameters['test' if test else 'train']
    if any(not np.array_equal(training[key], selected[key]) for key in ('neighbor', 'price', 'duration')):
        raise ValueError('Chengdu testing must retain training geography and simulated price model')

    rng_state = np.random.get_state()
    try:
        training_order = _process_didi121_order(training['order'], training['neighbor'])
        totals = training_order.sum((1, 2))
        driver_param = np.ones(121, dtype=np.int32)
        for threshold in (100, 400, 800):
            driver_param[totals >= threshold] += 3
        driver_param = (driver_param * driver_num / driver_param.sum()).astype(np.int32)
        for region in np.random.choice(121, driver_num - driver_param.sum(), replace=True):
            driver_param[region] += 1
        demand = (_process_didi121_order(selected['order'], training['neighbor']) if test
                  else training_order)
    finally:
        np.random.set_state(rng_state)

    split = 'test' if test else 'train'
    expected = metadata['statistics'][split]['effective_daily']
    if (not np.isfinite(demand).all() or (demand < 0).any()
            or demand[training['neighbor'] == 100].any()
            or not np.isclose(demand.sum(), expected['daily_orders'])
            or not np.isclose(demand.sum(1).max(), expected['max_regional_step_mean'])):
        raise ValueError('Chengdu effective demand differs from the approved preprocessing record')
    price = training['price'].copy()
    price[:, 1] /= 2
    origins = demand.sum(axis=1)
    order_num_dict = [{i: [origins[i, t]] for i in range(121)} for t in range(144)]
    env = CityReal(np.arange(121).reshape(11, 11), order_num_dict, [],
                   np.tile(driver_param, (144, 1)),
                   [0.2, 0.2, 0.15, 0.15, 0.1, 0.1, 0.05, 0.04, 0.01],
                   price, 6, 11, 11, 6, 144, 1, np.array([]), np.array([]),
                   neighbor_dis=training['neighbor'], order_param=training_order, fleet_help=False)
    # DGCN and initial supply remain training-only; counts and OD probabilities select the split.
    totals = demand.sum(axis=1, keepdims=True)
    env.order_param_prob = np.divide(demand, totals, out=np.zeros(demand.shape, dtype=np.float64), where=totals > 0)
    env.order_price_model = price_model
    print('city=chengdu split={} expected_daily_orders={} drivers={} graph_split=train '
          'supply_split=train preprocessing={} simulated_prices=true'.format(
              split, int(demand.sum()), driver_num, CHENGDU121_PREPROCESSING))
    print('city_price_protocol={} duration_source=simulator_service_steps income_multiplier={}'.format(
        CHENGDU121_PRICE_PROTOCOLS[price_model], 1.0 if price_model == 'tits_time_duration' else 0.1))
    return env, 11, 11, None, 121


def load_envs_city143(city, test=False, driver_num=None):
    if city not in ('chicago', 'sf'):
        raise ValueError('Unknown new city: {}'.format(city))
    data_dir = Path(__file__).resolve().parents[1] / 'data' / city
    metadata = json.loads((data_dir / 'metadata.json').read_text(encoding='utf-8'))
    parameters = {}
    for split in ('train', 'test') if test else ('train',):
        path = data_dir / metadata['files'][split]['name']
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != metadata['files'][split]['sha256']:
            raise ValueError('City dataset checksum mismatch: {}'.format(path))
        item = pickle.loads(payload)
        if (item['metadata']['city'] != city or item['metadata']['split'] != split
                or tuple(item['shape']) != (13, 11)
                or item['order'].shape != (143, 143, 144)
                or item['neighbor'].shape != (143, 143) or item['price'].shape != (10, 2)
                or not np.isfinite(item['order']).all() or (item['order'] < 0).any()
                or not np.isfinite(item['price']).all() or (item['price'][:, 0] <= 0).any()
                or (item['price'][:, 1] < 0).any()):
            raise ValueError('Invalid city dataset: {}'.format(path))
        parameters[split] = item
    training = parameters['train']
    selected = parameters['test' if test else 'train']
    if not (np.array_equal(training['neighbor'], selected['neighbor'])
            and np.array_equal(training['price'], selected['price'])):
        raise ValueError('Testing must use the training geography and price model')
    driver_num = driver_num if driver_num is not None else metadata['statistics']['recommended_driver_num']
    if driver_num < 1:
        raise ValueError('driver_num must be positive')
    driver_param = np.full(143, driver_num // 143, dtype=np.int32)
    driver_param[np.random.RandomState(0).choice(143, driver_num % 143, replace=False)] += 1
    demand = selected['order']
    origin_counts = demand.sum(axis=1)
    order_num_dict = [{i: [origin_counts[i, t]] for i in range(143)} for t in range(144)]
    env = CityReal(np.arange(143).reshape(13, 11), order_num_dict, [],
                   np.tile(driver_param, (144, 1)),
                   [0.2, 0.2, 0.15, 0.15, 0.1, 0.1, 0.05, 0.04, 0.01],
                   training['price'], 6, 13, 11, 6, 144, 1,
                   np.array([]), np.array([]), neighbor_dis=training['neighbor'],
                   order_param=training['order'], fleet_help=False)
    # DGCN reads order_param; the simulator samples the selected split via its counts and OD probabilities.
    totals = demand.sum(axis=1, keepdims=True)
    env.order_param_prob = np.divide(demand, totals, out=np.zeros_like(demand), where=totals > 0)
    print('city={} split={} expected_daily_orders={:.4f} drivers={} graph_split=train'.format(
        city, 'test' if test else 'train', demand.sum(), driver_num))
    return env, 13, 11, None, 143


if __name__ == '__main__':     

    load_envs_DiDi121(2000)
    #load_envs_NYU143(2000)
