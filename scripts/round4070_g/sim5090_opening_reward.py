"""Privileged conservative projected-cloth reward, never a passage label."""
import numpy as np


def projected_clear_fraction(nodes,faces,center_y,width,z_range=(.12,1.55),resolution=.02):
    """Union of actual triangles over ALL x, with one-cell dilation.

    The initial ordinary curtain has world-X normal. Projecting the whole
    surface into its YZ cross-section prevents pure forward deformation from
    earning opening reward. This is a conservative raster shaping signal;
    native collider clearance/safety remains the sole physical success gate.
    """
    import cv2
    nodes=np.asarray(nodes,float);faces=np.asarray(faces)
    if (nodes.ndim!=2 or nodes.shape[1]!=3 or not np.isfinite(nodes).all()
            or faces.ndim!=2 or faces.shape[1]!=3 or not np.issubdtype(faces.dtype,np.integer)
            or len(faces)==0 or faces.min()<0 or faces.max()>=len(nodes)
            or not np.isfinite([center_y,width,*z_range,resolution]).all()
            or width<=0 or resolution<=0 or z_range[1]<=z_range[0]):
        raise ValueError('INVALID_PROJECTED_CLOTH_CORRIDOR')
    ny=int(np.ceil(width/resolution));nz=int(np.ceil((z_range[1]-z_range[0])/resolution))
    # Border retained so triangles just outside can conservatively thicken in.
    occupied=np.zeros((nz+4,ny+4),np.uint8)
    yz=(nodes[:,[1,2]]-np.array([center_y-width/2,z_range[0]]))/resolution+2
    for triangle in yz[faces]:
        cv2.fillConvexPoly(occupied,np.rint(triangle).astype(np.int32),1)
    occupied=cv2.dilate(occupied,np.ones((3,3),np.uint8),iterations=1)
    return float(1-occupied[2:nz+2,2:ny+2].mean())
