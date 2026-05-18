import torch

SEED = 42
N_ENVS     = 4          
FRAME_SKIP = 3          
N_STEPS         = 1024   
PPO_EPOCHS      = 10     
MINI_BATCH_SIZE = 512   
CLIP_EPS      = 0.2      
GAMMA         = 0.99     
GAE_LAMBDA    = 0.95    
ENT_COEF      = 0.05     
ENT_COEF_END  = 0.005    
VF_COEF       = 0.5    
MAX_GRAD_NORM = 0.5    
TARGET_KL     = 0.02   
LR_START = 3e-4
LR_END   = 1e-5   
TOTAL_STEPS = 5_000_000  
EVAL_EVERY  = 50_000     
SAVE_EVERY  = 200_000    
CHECKPOINT_DIR = "checkpoints"
BEST_MODEL_PATH = f"{CHECKPOINT_DIR}/flappy_ppo_best.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
