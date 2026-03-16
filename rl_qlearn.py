#!/usr/bin/env python3
"""Q-Learning reinforcement learning agent."""
import random, sys

class GridWorld:
    def __init__(self, size=5):
        self.size=size; self.goal=(size-1,size-1); self.traps={(1,1),(2,3),(3,1)}
    def reset(self): self.pos=(0,0); return self.pos
    def step(self, action):
        moves={0:(0,-1),1:(0,1),2:(-1,0),3:(1,0)}
        dr,dc=moves[action]
        nr,nc=max(0,min(self.size-1,self.pos[0]+dr)),max(0,min(self.size-1,self.pos[1]+dc))
        self.pos=(nr,nc)
        if self.pos==self.goal: return self.pos, 10, True
        if self.pos in self.traps: return self.pos, -10, True
        return self.pos, -0.1, False

class QLearner:
    def __init__(self, actions=4, lr=0.1, gamma=0.99, epsilon=0.1):
        self.q={}; self.actions=actions; self.lr=lr; self.gamma=gamma; self.eps=epsilon
    def get_q(self, s, a): return self.q.get((s,a), 0.0)
    def choose(self, s):
        if random.random()<self.eps: return random.randrange(self.actions)
        return max(range(self.actions), key=lambda a: self.get_q(s,a))
    def learn(self, s, a, r, s2, done):
        future=0 if done else max(self.get_q(s2,a2) for a2 in range(self.actions))
        self.q[(s,a)]=self.get_q(s,a)+self.lr*(r+self.gamma*future-self.get_q(s,a))

if __name__ == "__main__":
    random.seed(42)
    env=GridWorld(); agent=QLearner()
    wins=0
    for ep in range(1000):
        s=env.reset(); total=0
        for _ in range(50):
            a=agent.choose(s); s2,r,done=env.step(a)
            agent.learn(s,a,r,s2,done); s=s2; total+=r
            if done: break
        if s==env.goal: wins+=1
        if (ep+1)%200==0: print(f"Episode {ep+1}: wins={wins}, total_reward={total:.1f}")
    print(f"Final win rate: {wins/1000:.1%}")
