from so101_env import SO101Env

env = SO101Env()
obs1, info1 = env.reset(seed=1)
obs2, info2 = env.reset(seed=1)
obs3, info3 = env.reset(seed=2)

print("seed 1       :", info1["tip"].round(4))
print("seed 1 again :", info2["tip"].round(4))
print("seed 2       :", info3["tip"].round(4))