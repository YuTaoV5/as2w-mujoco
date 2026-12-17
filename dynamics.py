from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj

ROOT = Path(__file__).resolve().parent

def compile_world():
    a = ET.parse(ROOT/'flat/as2w_scene.xml').getroot()
    b = ET.parse(ROOT/'flat/official.xml')
    world = b.find('worldbody')
    for e in a.find('asset'):
        if e.tag != 'mesh' or e.get('file') is None:
            b.find('asset').append(e)
    for e in a.find('worldbody'):
        if e.get('name') == 'base_link':
            continue
        for g in e.iter('geom'):
            g.set('solref', '0.02 1')
            if g.get('name') == 'ground':
                g.set('friction','1 .005 .0001')
        world.append(e)
    b.find('option').set('ccd_iterations','50')
    b.write(ROOT/'flat/benchmark.xml', encoding='utf-8')

class Dynamics:
    """Control order: FL FR RL RR x hip thigh calf, then wheels."""
    def __init__(self, profile='B', dt=.00125, xml=ROOT/'flat/benchmark.xml'):
        self.model = m = mj.MjModel.from_xml_path(str(xml))
        if profile not in ('B','C') or dt not in (.00125,.0025,.005):
            raise ValueError((profile,dt))
        m.opt.timestep = dt
        self.decim = round(.02/dt)
        self.data = mj.MjData(m)
        names = [f'robot/{leg}_{joint}_joint' for leg in ['FL','FR','RL','RR']
                 for joint in ['hip','thigh','calf','foot']]
        ids = [m.joint(n).id for n in names]
        self.order = np.arange(16).reshape(4,4)[:, :3].flatten().tolist()+[3,7,11,15]
        assert list(m.actuator_trnid[:,0]) == ids and m.nq==23 and m.nexclude==8
        self.qadr = m.jnt_qposadr[ids][self.order]
        self.vadr = m.jnt_dofadr[ids][self.order]
        if profile=='B':
            m.actuator_gainprm[:,0] = [55,55,55,1]*4
            m.actuator_biasprm[:,1] = [-55,-55,-55,0]*4
            m.actuator_biasprm[:,2] = [-2,-2,-2,-1]*4
        self.kp = -m.actuator_biasprm[:,1]
        self.kd = -m.actuator_biasprm[:,2]
        self.tau = np.tile([60,60,90,15],4)
        self.omega = np.tile([25,25,16.67,98.47],4)

    def q16(self): return self.data.qpos[self.qadr].copy()
    def dq16(self): return self.data.qvel[self.vadr].copy()
    def angvel_b(self): return self.data.qvel[3:6].copy()
    def gravity_b(self):
        w,x,y,z = self.data.qpos[3:7]
        return np.array([2*(w*y-x*z),-2*(w*x+y*z),2*(x*x+y*y)-1])

    def advance(self, target):
        u = np.empty(16)
        u[self.order] = target
        d = self.data
        for _ in range(self.decim):
            q,v = d.qpos[7:],d.qvel[6:]
            def bound(sign):
                t = self.tau*np.clip((sign-v/self.omega)/.30,-1,1)
                return (t+self.kd*v+self.kp*q)/self.model.actuator_gainprm[:,0]
            d.ctrl[:] = np.clip(u,bound(-1),bound(1))
            mj.mj_step(self.model,d)

if __name__=='__main__':
    compile_world()
    for profile in 'BC':
        s=Dynamics(profile)
        print(profile,s.model.body_subtreemass[1],s.model.actuator_ctrllimited)

