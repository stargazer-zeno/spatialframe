"""API person proposal plus real RTMW part candidates; no API target coordinates.

Called by recover_pipeline_tools_api_pose.py. The frozen grounding response may
include a target box but it is deliberately ignored: targets enclose actual pose
points, selected by a separate public-input API call and independently checked.
"""
from .tool_recovery_v5 import selected_tool as candidate_tool


def selected_tool(record,selected,image_size):
    tool=candidate_tool(record,selected,image_size)
    tool.update(recovery_version='tool_recovery_v7_api_pose',backend='fresh API person proposal + actual RTMW part candidates + API ID selection; independent API check')
    return tool
