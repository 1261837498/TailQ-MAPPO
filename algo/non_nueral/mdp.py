""" This is a RL algorithm with KM matching for order dispatching
need to build global message for training and implementing:
"""
import numpy as np
import pickle
import os 
from itertools import groupby
from scipy.optimize import linear_sum_assignment


class MdpAgent(object):
    """
    Policy iteration:
    :param:
    order_id, driver_id: start 0
    global_order_list: orders: [[order_id, start, end, self._p * 0.1, self._t],..]
    :return:: selected action
    """
    __slots__ = ('global_order_list', 'discount', 'city_time', '_value_state',
                 'time_num', 'node_num', '_n_state', 'global_driver_list')

    def __init__(self, time_num, node_num, discount=0.95):
        self.discount = discount  # discount for future value
        #  state[-1] = city_time,
        self._value_state = np.zeros([time_num + 1, node_num ])
        self._n_state = np.zeros([time_num + 1, node_num ])
        self.time_num = time_num

    # def initial_value(self):
        """Deprecated"""
        # self._value_state = np.zeros([self.time_num, self.node_num])
        # self._n_state = np.zeros([self.time_num, self.node_num])

    def save_MDP(self, directory, name='MDP'):
        path = os.path.join(directory, name + '.pkl')
        temporary = path + '.tmp'
        with open(temporary, 'wb') as handle:
            pickle.dump({'value': self._value_state, 'num': self._n_state}, handle)
        os.replace(temporary, path)

    def load_param(self, path):
        with open(path, 'rb') as handle:
            state = pickle.load(handle)
        value, count = np.asarray(state['value']), np.asarray(state['num'])
        if value.shape != self._value_state.shape or count.shape != self._n_state.shape:
            raise ValueError('MDP checkpoint time/region dimensions do not match the environment')
        if not np.isfinite(value).all() or not np.isfinite(count).all():
            raise ValueError('MDP checkpoint contains nonfinite values')
        self._value_state, self._n_state = value.copy(), count.copy()

    def step_update_value_from_value(self, city_time, global_order_list):
        """Compute Q-value of action in state"""
        '''
        for _order in global_order_list:
            if city_time + _order[4] > self.time_num:
                city_time = self.time_num - _order[4]
            self._n_state[city_time, _order[1]] += 1
            self._value_state[city_time, _order[1]] += \
                (1 / self._n_state[city_time, _order[1]]) *\
                 (  pow(self.discount, _order[4]) * self._value_state[city_time + _order[4], _order[2]] \
                + _order[3] -self._value_state[city_time, _order[1]]  )
        '''
        for _order in global_order_list:
            end_time=city_time + _order[4]
            if end_time > self.time_num:
                end_time=self.time_num
            self._n_state[city_time, _order[1]] += 1
            self._value_state[city_time, _order[1]] += \
                (1 / self._n_state[city_time, _order[1]]) *\
                 (  pow(self.discount, _order[4]) * self._value_state[end_time, _order[2]] \
                + _order[3] -self._value_state[city_time, _order[1]]  )
        

    # def step_generate_action(self):
    """Deprecated"""
    #     km_array = np.zeros([len(self.global_order_list), len(self.global_driver_list)])
    #     for _order_index in range(km_array.shape[0]):
    #         for _driver_index in range(km_array.shape[1]):
    #             km_array[_order_index, _driver_index] = \
    #                 self._value_state[self.city_time, self.global_driver_list[_driver_index][1]] \
    #                 - self._value_state[self.city_time, self.global_order_list[_order_index][2]]
    #
    #     select_driver, select_order = linear_sum_assignment(km_array)
    #     return select_driver, select_order

    def act(self, city_time, global_order_list, update=True):
        if update:
            self.step_update_value_from_value(city_time, global_order_list)
        scored = []
        for order in global_order_list:
            q_value = (self.discount ** order[4]
                       * self._value_state[min(city_time + order[4], self.time_num), order[2]]
                       - self._value_state[city_time, order[1]] + order[3])
            scored.append((order[0], q_value))
        action_ids = [[] for _ in range(self._value_state.shape[1])]
        for pair, _ in sorted(scored, key=lambda item: item[1], reverse=True):
            action_ids[pair[0]].append(pair)
        return action_ids

    def store_transitions(self):
        pass

    def train(self):
        pass












