"""Optional post-probe route duration; exploration and physical limits intact."""
import math


def leg_budget_s(protocol):
    value=protocol.get('feedback_leg_time_budget_s')
    if value is None:return 35.
    value=float(value)
    if (not math.isfinite(value) or value!=50.
            or protocol.get('postdecision_execution_revision')!='EXPA_ROUTE_LEG_50S_V1'
            or protocol.get('experiment_a_fast_mode') is not True):
        raise ValueError('UNREGISTERED_FEEDBACK_ROUTE_TIME_BUDGET')
    return value
