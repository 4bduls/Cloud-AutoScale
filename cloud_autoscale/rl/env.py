import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional

class AutoscaleEnv(gym.Env):
    """
    RL Environment for Cloud Autoscaling.
    
    State Space (9 dims):
    [
        current_utilization,
        current_demand_norm,    # Normalized demand
        current_machines_norm,  # Normalized machines
        util_lag1,
        util_lag2,
        util_lag3,
        forecast_t1_norm,
        forecast_t3_norm,
        forecast_t6_norm
    ]
    
    Action Space (Discrete 5):
    0: Scale -10
    1: Scale -5
    2: Do nothing
    3: Scale +5
    4: Scale +10
    """
    
    def __init__(
        self, 
        demand_df: pd.DataFrame,
        sim_config: Dict[str, Any],
        autoscaler_config: Dict[str, Any]
    ):
        super(AutoscaleEnv, self).__init__()
        
        self.demand_df = demand_df.reset_index(drop=True)
        self.sim_config = sim_config
        self.autoscaler_config = autoscaler_config
        
        # Simulation parameters
        self.min_machines = sim_config['min_machines']
        self.max_machines = sim_config['max_machines']
        self.machine_capacity = sim_config['machine_capacity']
        self.step_minutes = sim_config['step_minutes']
        self.cost_per_hour = sim_config['cost_per_machine_per_hour']
        
        # Action mapping
        self.action_mapping = autoscaler_config.get('action_mapping', [-10, -5, 0, 5, 10])
        self.action_space = spaces.Discrete(len(self.action_mapping))
        
         # Observation space
        # New state vector (23 dims):
        # [
        #   0:  utilization,
        #   1:  demand_norm,
        #   2:  current_machines_norm,
        #   3:  cpu_lag1,
        #   4:  cpu_lag2,
        #   5:  cpu_lag3,
        #   6:  cpu_lag6,
        #   7:  cpu_lag12,
        #   8:  mem_lag1,
        #   9:  mem_lag2,
        #   10: mem_lag3,
        #   11: mem_lag6,
        #   12: mem_lag12,
        #   13: cpu_ma3,
        #   14: cpu_ma6,
        #   15: cpu_ma12,
        #   16: mem_ma3,
        #   17: mem_ma6,
        #   18: mem_ma12,
        #   19: cpu_diff1,
        #   20: mem_diff1,
        #   21: sin_day,
        #   22: cos_day
        # ]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(23,), dtype=np.float32
        )
        
        # State variables
        self.current_step = 0
        self.current_machines = self.min_machines
        self.util_history = [0.0, 0.0, 0.0]  # Lag 1, 2, 3
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.current_step = 0
        self.current_machines = self.min_machines
        self.util_history = [0.0, 0.0, 0.0]
        
        # Get initial state
        state = self._get_state()
        info = {}
        
        return state, info
    
    def step(self, action_idx):
        # Decode action
        scale_delta = self.action_mapping[action_idx]
        
        # Apply action
        self.current_machines += scale_delta
        self.current_machines = max(self.min_machines, min(self.current_machines, self.max_machines))
        
        # Get current demand (at this new step)
        # Note: In simulator, we decide for *this* step based on *this* step's demand?
        # Usually, we decide at t for t+1, or we decide at t and it applies immediately?
        # The simulator code:
        # 1. Calc util for current step (based on machines from prev step?)
        # Actually simulator:
        # self.current_machines = min_machines (init)
        # loop:
        #   calc util (demand / current_capacity)
        #   decide()
        #   update current_machines
        # This means the decision affects the *next* step's capacity effectively?
        # No, in the simulator loop:
        #   calc util (using current_machines) -> this is "simulating" the step
        #   decide -> produces action
        #   update machines -> ready for NEXT loop iteration
        # So action at T affects capacity at T+1.
        
        # Current step demand (for reward calculation of the *result* of previous action)
        # Wait, RL usually works as:
        # S_t -> A_t -> R_t+1, S_t+1
        # Here:
        # S_t includes current utilization (at step t).
        # A_t modifies machines.
        # S_t+1 is state at step t+1 (new demand, new machines).
        
        # So we are at `current_step`.
        # We observe S_t.
        # We take A_t.
        # We move to t+1.
        # We calculate R based on what happened at t+1?
        # Or R based on "how good was the state I just left"?
        # Standard: Reward is received *after* transition.
        # So we apply action, increment time, observe new state/violation, return that reward.
        
        # Apply action limits
        prev_machines = self.current_machines # This was machines at step t (modified by action? No.)
        
        # In simulator:
        # machines are updated at END of loop.
        # So for step t, we use machines determined at t-1.
        # Then we decide delta.
        # Then we update machines.
        # So the delta affects t+1.
        
        # So:
        # 1. Apply delta to get machines for t+1.
        # 2. Increment step.
        # 3. Read demand at t+1.
        # 4. Calc util at t+1.
        # 5. Calc reward.
        
        self.current_step += 1
        terminated = self.current_step >= len(self.demand_df) - 1
        truncated = False
        
        if terminated:
            # Can't calculate next state properly if we are done
            # Just return current state and 0 reward
            return self._get_state(), 0.0, terminated, truncated, {}
            
        row = self.demand_df.iloc[self.current_step]
        
        # Current demand
        cpu_demand = float(row['cpu_demand'])
        mem_demand = float(row['mem_demand'])
        total_demand = max(cpu_demand, mem_demand)
        
        # Capacity
        capacity = self.current_machines * self.machine_capacity
        
        # Utilization
        if capacity > 0:
            utilization = total_demand / capacity
        else:
            utilization = 999.0 # Should not happen
            
        # Update history
        self.util_history.pop(0)
        self.util_history.append(utilization)
        
        # Calculate Reward
        reward = self._calculate_reward(utilization, scale_delta, self.current_machines)
        
        # Next State
        state = self._get_state()
        
        return state, reward, terminated, truncated, {}
        
    def _get_state(self):
        # Pick the current row (or last row as fallback)
        if self.current_step >= len(self.demand_df):
            row = self.demand_df.iloc[-1]
        else:
            row = self.demand_df.iloc[self.current_step]

        # Demand & utilization
        cpu_demand = float(row["cpu_demand"])
        mem_demand = float(row["mem_demand"])
        demand = max(cpu_demand, mem_demand)

        capacity = self.current_machines * self.machine_capacity
        utilization = demand / capacity if capacity > 0 else 0.0

        # Build state vector from precomputed features in demand_df
        # NOTE: All lag/MA/diff features were created in train.py
        state = np.array(
            [
                # 0–2: core scaling context
                utilization,
                demand / 1000.0,            # normalized demand
                self.current_machines / 1000.0,

                # 3–7: CPU lags
                float(row["cpu_lag1"]),
                float(row["cpu_lag2"]),
                float(row["cpu_lag3"]),
                float(row["cpu_lag6"]),
                float(row["cpu_lag12"]),

                # 8–12: MEM lags
                float(row["mem_lag1"]),
                float(row["mem_lag2"]),
                float(row["mem_lag3"]),
                float(row["mem_lag6"]),
                float(row["mem_lag12"]),

                # 13–18: rolling means (shifted)
                float(row["cpu_ma3"]),
                float(row["cpu_ma6"]),
                float(row["cpu_ma12"]),
                float(row["mem_ma3"]),
                float(row["mem_ma6"]),
                float(row["mem_ma12"]),

                # 19–20: first differences
                float(row["cpu_diff1"]),
                float(row["mem_diff1"]),

                # 21–22: cyclical time-of-day
                float(row["sin_day"]),
                float(row["cos_day"]),
            ],
            dtype=np.float32,
        )

        return state

    def _calculate_reward(self, utilization, action_delta, machines):
        # -100 if violation
        if utilization > 1.0:
            return -100.0

        target = 0.6
        error = abs(utilization - target)
        term_util = -(error ** 2) * 10.0
        
        # - cost_per_machine_step
        # cost = machines * rate * (step_mins/60)
        cost_step = machines * self.cost_per_hour * (self.step_minutes / 60.0)
        term_cost = -1.0 * cost_step
        
        # varying action penalty - stronger when closer to target
        action_weight = max(0.0, 1.0 - error / 0.3)  # error=0 -> 1; error>=0.3 -> 0
        term_action = -0.5 * abs(action_delta) * action_weight
        
        return term_util + term_cost + term_action 
        
    # def _calculate_reward(self, utilization, action_delta, machines): #  very harsh on scaling up/down
    #     # 1. SLA violation penalty (reduce from -100)
    #     if utilization > 1.0:
    #         return -50.0

    #     # 2. Utilization target (0.55 instead of 0.60)
    #     term_util = -((utilization - 0.55) ** 2) * 3.0

    #     # 3. Cost penalty (increase weight 20x)
    #     cost_step = machines * self.cost_per_hour * (self.step_minutes / 60.0)
    #     term_cost = -5.0 * cost_step      # previously -1 * cost_step

    #     # 4. Action penalty (increase 10x)
    #     term_action = -1.0 * abs(action_delta)   # previously -0.1

        # return term_util + term_cost + term_action


