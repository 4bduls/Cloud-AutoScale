import torch
import numpy as np
import pandas as pd
from pathlib import Path
import yaml
from tqdm import tqdm
from typing import Dict, Any

from cloud_autoscale.data import SyntheticLoader, GCP2019Loader
from cloud_autoscale.rl.agent import DQNAgent
from cloud_autoscale.rl.env import AutoscaleEnv

def train_rl(config: Dict[str, Any], output_dir: Path):
    """
    Train RL agent.
    """
    print("=" * 70)
    print("RL TRAINING START")
    print("=" * 70)
    
    # 1. Load Data
    print("📊 Loading training data...")
    if config['mode'] == 'synthetic':
        loader = SyntheticLoader(
            pattern=config['data'].get('synthetic_pattern', 'periodic'),
            duration_minutes=config['data'].get('duration_minutes', 1440),
            step_minutes=config['simulation']['step_minutes'],
            seed=42
        )
    elif config['mode'] == 'gcp_2019':
        loader = GCP2019Loader(
            processed_dir=config['data']['processed_dir'],
            step_minutes=config['simulation']['step_minutes'],
            duration_minutes=config['data'].get('duration_minutes')
        )
    else:
        raise ValueError(f"Unknown mode: {config['mode']}")
        
    demand_df = loader.load()
    print(f"   ✓ Loaded {len(demand_df)} steps")

    # ============================================================
    # 1b. Create time-series features for RL (NO DATA LEAKAGE)
    # ============================================================
    print("🧮 Creating RL features (no leakage)...")
    print("=" * 70)

    df_features = demand_df.copy()

    # 0. (Optional) sanity check
    required_cols = ["cpu_demand", "mem_demand", "step"]
    for c in required_cols:
        if c not in df_features.columns:
            raise ValueError(f"Required column '{c}' missing from demand_df for RL features.")

    # 1. Lag features for CPU and MEM
    print("\n[1/4] Lag features...")
    for lag in [1, 2, 3, 6, 12]:
        df_features[f"cpu_lag{lag}"] = df_features["cpu_demand"].shift(lag)
        df_features[f"mem_lag{lag}"] = df_features["mem_demand"].shift(lag)
    print("  ✓ Created CPU/MEM lag features (1,2,3,6,12)")

    # 2. Rolling means (SHIFT(1) FIRST to avoid leakage)
    print("\n[2/4] Rolling means (shifted, no leakage)...")
    for w in [3, 6, 12]:
        df_features[f"cpu_ma{w}"] = (
            df_features["cpu_demand"]
            .shift(1)
            .rolling(window=w, min_periods=1)
            .mean()
        )
        df_features[f"mem_ma{w}"] = (
            df_features["mem_demand"]
            .shift(1)
            .rolling(window=w, min_periods=1)
            .mean()
        )
    print("  ✓ Created CPU/MEM rolling means (3,6,12)")

    # 3. Differencing (SHIFT(1) BEFORE diff to avoid leakage)
    print("\n[3/4] Differencing (shifted, no leakage)...")
    df_features["cpu_diff1"] = df_features["cpu_demand"].shift(1).diff()
    df_features["mem_diff1"] = df_features["mem_demand"].shift(1).diff()
    print("  ✓ Created CPU/MEM first differences")

    # 4. Cyclical time-of-day features
    print("\n[4/4] Cyclical day features...")
    # Assumes 'step' is a counter where 288 steps = 1 day at 5-min resolution
    df_features["sin_day"] = np.sin(2 * np.pi * df_features["step"] / 288.0)
    df_features["cos_day"] = np.cos(2 * np.pi * df_features["step"] / 288.0)
    print("  ✓ Created sin_day / cos_day")

    # 5. Drop rows with NaNs introduced by lag/rolling/diff
    print("\n[5/5] Cleaning feature dataframe...")
    rows_before = len(df_features)
    df_clean = df_features.dropna().reset_index(drop=True)
    rows_after = len(df_clean)
    print(f"  ✓ Rows before: {rows_before:,}")
    print(f"  ✓ Rows after:  {rows_after:,}")
    print(f"  ✓ Dropped:     {rows_before - rows_after:,}")
    print("=" * 70)

    # Use cleaned, feature-augmented DF as the environment's demand_df
    demand_df = df_clean
    
    # 2. Initialize Environment
    print("🌍 Initializing environment...")
    env = AutoscaleEnv(
        demand_df=demand_df,
        sim_config=config['simulation'],
        autoscaler_config=config['autoscaler']
    )
    
    # 3. Initialize Agent
    print("🤖 Initializing DQN agent...")
    rl_config = config['training']
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"   Device: {device}")
    
    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=float(rl_config['lr']),
        gamma=float(rl_config['gamma']),
        epsilon_start=float(rl_config['epsilon_start']),
        epsilon_end=float(rl_config['epsilon_end']),
        epsilon_decay=float(rl_config['epsilon_decay']),
        replay_size=int(rl_config['replay_size']),
        batch_size=int(rl_config['batch_size']),
        device=device
    )
    
    # 4. Training Loop
    num_episodes = int(rl_config['num_episodes'])
    max_steps = int(rl_config.get('max_steps', len(demand_df)))
    
    print(f"▶️  Starting training for {num_episodes} episodes...")
    
    best_reward = -float('inf')
    model_dir = output_dir / "model_rl"
    model_dir.mkdir(parents=True, exist_ok=True)
    
    metrics = []
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        
        pbar = tqdm(range(max_steps), desc=f"Ep {episode+1}/{num_episodes}", leave=False)
        for step in pbar:
            action = agent.act(state)
            next_state, reward, done, truncated, _ = env.step(action)
            
            agent.memory.push(state, action, reward, next_state, done)
            agent.update()
            
            state = next_state
            episode_reward += reward
            
            if done or truncated:
                break
                
        metrics.append({
            'episode': episode,
            'reward': episode_reward,
            'epsilon': agent.epsilon
        })
        
        print(f"   Episode {episode+1}: Reward = {episode_reward:.2f}, Epsilon = {agent.epsilon:.4f}")
        
        # Save best model
        if episode_reward > best_reward:
            best_reward = episode_reward
            agent.save(str(model_dir / "agent_policy_best.pth"))
            
        # Always save latest
        agent.save(str(model_dir / "agent_policy.pth"))
        
    # Save training metrics
    pd.DataFrame(metrics).to_csv(output_dir / "training_metrics.csv", index=False)
    print(f"✅ Training completed. Model saved to {model_dir}")

