import gymnasium as gym

from . import agents

for task, env_cfg, agent_cfg in (
    ("RPO-Blind", "RPOBlindEnvCfg", "RPOBlindAgentCfg"),
    ("RPO-Blind-Kick", "RPOBlindKickEnvCfg", "RPOBlindKickAgentCfg"),
    ("RPO-Blind-Final", "RPOBlindFinalEnvCfg", "RPOBlindKickAgentCfg"),
    ("RPO-Blind-Polish", "RPOBlindPolishEnvCfg", "RPOBlindKickAgentCfg"),
    ("RPO-Blind-Still", "RPOBlindStillEnvCfg", "RPOBlindKickAgentCfg"),
    ("RPO-Blind-Still-Spin", "RPOBlindStillSpinEnvCfg", "RPOBlindKickAgentCfg"),
    ("RPO-Blind-Play", "RPOBlindPlayEnvCfg", "RPOBlindAgentCfg"),
):
    gym.register(
        id=task,
        entry_point=f"{__name__}.blind_env:BlindEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rpo_blind_env_cfg:{env_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rpo_blind_agent_cfg:{agent_cfg}",
        },
    )
