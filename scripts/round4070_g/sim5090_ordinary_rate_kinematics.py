"""Instantaneous own-robot FK velocity; no scene or native world-state inputs.

Joint rates and body IMU rates are synchronized physics observations. The
stationary-foot base-velocity approximation is for standing contact only; it
does not certify surface speeds or replace independent physical protection.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def point_velocity(kin,link,q,qdot,vertices):
    chain=[]
    while link in kin.joints:
        joint=kin.joints[link];chain.append(joint);link=joint.find('parent').get('link')
    transform=np.eye(4);axes=[]
    for joint in reversed(chain):
        origin=joint.find('origin');step=np.eye(4)
        if origin is not None:
            step[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
            step[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
        transform=transform@step
        if joint.get('type')!='fixed':
            axis=np.fromstring(joint.find('axis').get('xyz'),sep=' ')
            axes.append((transform[:3,3].copy(),transform[:3,:3]@axis,qdot.get(joint.get('name'),0.)))
            step=np.eye(4);step[:3,:3]=Rotation.from_rotvec(axis*q.get(joint.get('name'),0.)).as_matrix()
            transform=transform@step
    points=np.asarray(vertices)@transform[:3,:3].T+transform[:3,3];velocity=np.zeros_like(points)
    for origin,axis,speed in axes:velocity+=np.cross(axis,points-origin)*speed
    return points,velocity


def instantaneous_surface_velocity(kin,q,qdot,vertices,gyro,gravity,odometry):
    gyro=np.asarray(gyro);g=np.asarray(gravity)
    roll=np.arctan2(-g[1],-g[2]);pitch=np.arcsin(np.clip(g[0],-1,1));yaw=np.arctan2(odometry[1,0],odometry[0,0])
    rotation=Rotation.from_euler('xyz',[roll,pitch,yaw]).as_matrix()
    feet=[point_velocity(kin,s+'_ankle_roll_link',q,qdot,[[0.,0.,0.]]) for s in ('left','right')]
    base_velocity=-np.mean([v[0]+np.cross(gyro,p[0]) for p,v in feet],axis=0)
    vx=[];norm=[]
    for side,own_vertices in zip(('left','right'),vertices):
        points,velocity=point_velocity(kin,side+'_rubber_hand',q,qdot,own_vertices)
        world=(velocity+np.cross(gyro,points)+base_velocity)@rotation.T
        vx.append(np.max(abs(world[:,0])));norm.append(np.max(np.linalg.norm(world,axis=-1)))
    return np.asarray(vx),np.asarray(norm)
