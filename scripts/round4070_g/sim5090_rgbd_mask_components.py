"""Remove tiny disconnected sensor-mask islands, never recover hidden edges."""
import numpy as np
import cv2


def remove_tiny_mask_islands(mask):
    image=np.asarray(mask,dtype=np.uint8)
    count,labels,stats,_=cv2.connectedComponentsWithStats(image,connectivity=8)
    if count<=2:return image.astype(bool),0
    areas=stats[1:,cv2.CC_STAT_AREA];main=1+int(np.argmax(areas))
    dominant=int(areas.max());total=int(areas.sum())
    # A multi-panel/fragmented mask remains fragmented. This correction applies
    # only when one visually connected panel accounts for at least95% of pixels.
    if dominant<.95*total:return image.astype(bool),0
    small=[i for i in range(1,count) if i!=main and stats[i,cv2.CC_STAT_AREA]<=min(64,.005*dominant)]
    cleaned=image.astype(bool)&~np.isin(labels,small)
    return cleaned,int(image.sum()-cleaned.sum())
