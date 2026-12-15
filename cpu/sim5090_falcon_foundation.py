import numpy as np
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation
class ArmKinematics:
    def __init__(self, urdf):
        tree=ET.parse(urdf);self.joints={j.find('child').get('link'):j for j in tree.findall('joint')}
    def pose(self, link, q):
        chain=[]
        while link in self.joints:
            j=self.joints[link];chain.append(j);link=j.find('parent').get('link')
        transform=np.eye(4)
        for j in reversed(chain):
            origin=j.find('origin'); xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            t=np.eye(4);t[:3,:3]=Rotation.from_euler('xyz',rpy).as_matrix();t[:3,3]=xyz;transform=transform@t
            if j.get('type')!='fixed':
                axis=np.fromstring(j.find('axis').get('xyz'),sep=' ');t=np.eye(4);t[:3,:3]=Rotation.from_rotvec(axis*q.get(j.get('name'),0.)).as_matrix();transform=transform@t
        return transform
