"""Merge a fixed head (point-ish box mass) into RPO torso_link for URDF and MJCF."""
import numpy as np, re, sys, xml.etree.ElementTree as ET
HEAD_M = 3.0
HEAD_COM = np.array([0.0, 0.0, 0.37])        # torso_link frame, ~11cm above torso collision top
HEAD_BOX = np.array([0.16, 0.18, 0.20])      # approx head size (x,y,z)
def box_I(m, s):
    a, b, c = s
    return np.diag([m/12*(b*b+c*c), m/12*(a*a+c*c), m/12*(a*a+b*b)])
def merge(m1, c1, I1, m2, c2, I2):
    m = m1 + m2; c = (m1*c1 + m2*c2)/m
    def shift(I, mm, d):
        return I + mm*(np.dot(d, d)*np.eye(3) - np.outer(d, d))
    return m, c, shift(I1, m1, c1-c) + shift(I2, m2, c2-c)
def urdf(path_in, path_out):
    t = ET.parse(path_in); r = t.getroot()
    l = [x for x in r.findall('link') if x.get('name') == 'torso_link'][0]
    i = l.find('inertial'); o = i.find('origin'); ms = i.find('mass'); it = i.find('inertia')
    c1 = np.array(list(map(float, o.get('xyz').split()))); m1 = float(ms.get('value'))
    g = {k: float(it.get(k)) for k in ['ixx','ixy','ixz','iyy','iyz','izz']}
    I1 = np.array([[g['ixx'],g['ixy'],g['ixz']],[g['ixy'],g['iyy'],g['iyz']],[g['ixz'],g['iyz'],g['izz']]])
    m, c, I = merge(m1, c1, I1, HEAD_M, HEAD_COM, box_I(HEAD_M, HEAD_BOX))
    o.set('xyz', ' '.join(f'{v:.8f}' for v in c)); ms.set('value', f'{m:.8f}')
    for k,(a,b) in dict(ixx=(0,0),ixy=(0,1),ixz=(0,2),iyy=(1,1),iyz=(1,2),izz=(2,2)).items(): it.set(k, f'{I[a,b]:.8f}')
    col = ET.SubElement(l, 'collision'); co = ET.SubElement(col, 'origin', xyz=' '.join(map(str, HEAD_COM)), rpy='0 0 0')
    ET.SubElement(ET.SubElement(col, 'geometry'), 'box', size=' '.join(map(str, HEAD_BOX)))
    t.write(path_out); print('URDF torso:', m, c, np.diag(I))
    return m, c, I
def mjcf(path_in, path_out, m, c, I):
    s = open(path_in).read()
    # torso body in mjcf: find '<body name="torso_link"' then its first <inertial .../>
    k = s.index('<body name="torso_link"'); j = s.index('<inertial', k); e = s.index('/>', j) + 2
    w, V = np.linalg.eigh(I)
    if np.linalg.det(V) < 0: V[:, 0] *= -1
    from scipy.spatial.transform import Rotation as R
    q = R.from_matrix(V).as_quat()  # x y z w
    new = (f'<inertial pos="{c[0]:.8f} {c[1]:.8f} {c[2]:.8f}" quat="{q[3]:.8f} {q[0]:.8f} {q[1]:.8f} {q[2]:.8f}" '
           f'mass="{m:.8f}" diaginertia="{w[0]:.8f} {w[1]:.8f} {w[2]:.8f}"/>\n'
           f'          <geom name="head_col" type="box" size="{HEAD_BOX[0]/2} {HEAD_BOX[1]/2} {HEAD_BOX[2]/2}" '
           f'pos="{HEAD_COM[0]} {HEAD_COM[1]} {HEAD_COM[2]}" rgba="0.3 0.3 0.8 1"/>')
    print('MJCF old:', s[j:e]); s = s[:j] + new + s[e:]
    open(path_out, 'w').write(s)
if __name__ == '__main__':
    d = sys.argv[1]
    m, c, I = urdf(f'{d}/urdf/rpo.urdf', f'{d}/urdf/rpo_head.urdf')
    for name in ['rpo', 'rpo_terrain', 'rpo_stairs']:
        mjcf(f'{d}/mjcf/{name}.xml', f'{d}/mjcf/{name}_head.xml', m, c, I)
