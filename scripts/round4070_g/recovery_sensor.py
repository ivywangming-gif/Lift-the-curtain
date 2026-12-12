"""Simulate a fixed torso-camera joint without using a stale parent USD transform."""


def bind_camera_for_exposure(camera,robot,config):
    # Only the physical sensor is repositioned. No body, control target, sensor
    # extrinsic estimate or perception output is written here.
    from isaaclab.utils.math import combine_frame_transforms
    index=robot.body_names.index(config['parent_link'])
    p=robot.data.body_link_pos_w[:,index]
    q=robot.data.body_link_quat_w[:,index]
    position,orientation=combine_frame_transforms(
        p,q,p.new_tensor([config['position_link_m']]),q.new_tensor([config['orientation_world_convention_wxyz']]))
    camera.set_world_poses(position,orientation,convention='world')
