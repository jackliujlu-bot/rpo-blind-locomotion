from isaaclab.utils import configclass

from robolab.tasks.direct.base.agents.rpo_agent_cfg import RPORoughAgentCfg


@configclass
class RPOBlindAgentCfg(RPORoughAgentCfg):
    experiment_name = "rpo_blind"
    wandb_project = "rpo_blind"
    logger = "tensorboard"
    max_iterations = 12000
    save_interval = 500


@configclass
class RPOBlindKickAgentCfg(RPOBlindAgentCfg):
    max_iterations = 6000
    resume = True
    load_run = "stage1"
