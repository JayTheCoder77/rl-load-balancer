import sys,os
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","src"))
from sdn_rl.config import Config
from sdn_rl.environment import LoadBalancingEnv
cfg=Config.load().raw
env=LoadBalancingEnv(cfg,seed=42,scenario="medium"); s=env.reset(); print("state",s.shape,"actions",env.valid_actions());
for i in range(5): s,r,d,info=env.step(i%len(env.valid_actions())); print(i,r,info["throughput_mbps"],info["latency"],info["packet_loss"])
print("SMOKE TEST PASSED")
