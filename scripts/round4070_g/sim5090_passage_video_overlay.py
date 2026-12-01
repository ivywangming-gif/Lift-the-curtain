"""Display only saved controller target and the matching actual RGB-D frame."""
import numpy as np

def annotate(picture,frame,command,map_record):
    import cv2
    if not map_record or not command or command.get('visual_target_odom_m') is None:return picture
    image=picture.copy();k=frame['intrinsic'];camera=frame['camera_to_robot'];odom=frame['robot_to_odometry']
    # Draw the body centerline at pelvis-relative +.15m for readability; this
    # is an overlay location, not an observed cloth node or opening boundary.
    q=np.r_[command['visual_target_odom_m'],.15,1.]
    body_point=np.linalg.inv(odom)@q
    body_point[:3]=np.asarray(command.get('body_to_gravity',np.eye(3))).T@body_point[:3]
    camera_point=np.linalg.inv(camera)@body_point
    h,w=image.shape[:2]
    if camera_point[2]>.05:
        uv=(k@camera_point[:3]);uv=uv[:2]/uv[2];x,y=np.rint(np.clip(uv,[12,12],[w-12,h-12])).astype(int)
        cv2.drawMarker(image,(int(x),int(y)),(0,0,255),cv2.MARKER_CROSS,24,2)
    cv2.putText(image,'SAVED RGB-D BODY TARGET / OWN ODOM',(10,h-35),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,255),2)
    cv2.putText(image,f"visible width={map_record['width_m']:.2f}m; side allowance={map_record['allowance_m']:.2f}m",(10,h-12),cv2.FONT_HERSHEY_SIMPLEX,.43,(0,255,255),1)
    return image
