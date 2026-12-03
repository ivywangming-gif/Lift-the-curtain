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
    width=map_record.get('width_m')
    geometry_text=(f"visible width={width:.2f}m; side allowance={map_record['allowance_m']:.2f}m"
                   if width is not None else 'OBSERVED LOCAL PLANE; APERTURE EDGES NOT OBSERVED; CENTER ROUTE')
    cv2.putText(image,geometry_text,(10,h-12),cv2.FONT_HERSHEY_SIMPLEX,.43,(0,255,255),1)
    return image


def annotate_nudge(picture,frame,command,map_record,ik_plan):
    """Observed edge/wall boundaries and saved encoder-IK goal, never truth."""
    import cv2
    result=annotate(picture,frame,command,map_record)
    camera=frame['camera_to_robot'];odom=frame['robot_to_odometry']
    tilt=np.asarray(command.get('body_to_gravity',np.eye(3)))
    h,w=result.shape[:2];k=frame['intrinsic']
    def project_body(point):
        q=np.linalg.inv(camera)@np.r_[point,1.]
        if q[2]<=.05:return None
        uv=k@q[:3];uv=uv[:2]/uv[2]
        if np.any(uv<0)or uv[0]>=w or uv[1]>=h:return None
        return tuple(np.rint(uv).astype(int))
    if map_record:
        for sign,word in ((-1,'R WALL EDGE'),(1,'L WALL EDGE')):
            point=np.array(map_record['point'])+sign*map_record['width_m']/2*np.array(map_record['tangent'])
            point[2]=.05
            body=np.linalg.inv(odom)@np.r_[point,1.];body[:3]=tilt.T@body[:3]
            xy=project_body(body[:3])
            if xy:
                cv2.drawMarker(result,xy,(0,255,255),cv2.MARKER_DIAMOND,18,2)
                cv2.putText(result,word,(max(1,xy[0]-35),max(12,xy[1]-12)),cv2.FONT_HERSHEY_SIMPLEX,.35,(0,255,255),1)
    if ik_plan and ik_plan.get('fit'):
        if ik_plan.get('version')=='DIAGONAL_CONTACT_SWEEP_V47':
            points=[project_body(np.asarray(v['target_root_m']))for v in ik_plan['fit']]
            for a,b in zip(points[:-1],points[1:]):
                if a and b:cv2.line(result,a,b,(255,100,255),2)
            contact=project_body(np.asarray(ik_plan['contact']))
            if contact:cv2.drawMarker(result,contact,(0,150,255),cv2.MARKER_CROSS,22,2)
        goal=np.asarray(ik_plan['fit'][-1]['target_root_m'])
        xy=project_body(goal)
        if xy:
            cv2.drawMarker(result,xy,(255,100,255),cv2.MARKER_TILTED_CROSS,22,2)
            cv2.putText(result,'SAVED IK GOAL / '+ik_plan['hand'].upper(),(max(1,xy[0]-60),max(15,xy[1]-15)),cv2.FONT_HERSHEY_SIMPLEX,.38,(255,100,255),1)
    return result
