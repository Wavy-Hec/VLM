"""The questions the navigators ask Qwen. The wording is part of the experiment, so changes affect
results. evaluate_g1.py has two more.

Names in braces are filled in when the question is asked, and doubled braces reach Qwen as single
ones. A backslash at the end of a line joins it to the next one, so Qwen gets the two as one line.
The _HISTORY versions are for when Qwen also sees past frames. {path} is "clear" or "blocked".
"""

EVERYTHING = """You are guiding a robot toward the {target}.

Determine:
1. Is the {target} visible in the image?
2. If the {target} is visible, is there any other object between the robot and the {target} \
that blocks the direct path to it?
3. A normalized heading change in [-1, 1] to steer toward the center of the {target}
4. The 2D bounding box of the {target} as [x1, y1, x2, y2] \
in a 0-1000 coordinate grid (top-left origin)

Important:
- Objects on the floor can block the path.
- Do not ignore low obstacles on the floor.
- A blocking object is any object the robot would likely collide with \
if it moved directly toward the {target}.

Heading definition:
- negative = turn left
- positive = turn right
- 0 = go straight
- magnitude = how strong the turn should be

Important:
- If the target is not visible, set target_visible to false.
- If the target is not visible, set object_blocking to false.
- If the target is not visible, still return valid JSON and set bbox_2d to [0, 0, 0, 0].

Return only JSON:
{{"target_visible": true or false, "object_blocking": true or false, \
"heading_change": heading change value between -1 and 1, "bbox_2d": [x1, y1, x2, y2]}}"""

EVERYTHING_HISTORY = """You are guiding a robot toward the {target}.

You will see {n_past} past frame(s) followed by the current frame (the last image).
Use the history to track the {target}'s recent position and the robot's progress, \
but answer based on the CURRENT frame (the last image).

Determine for the current frame:
1. Is the {target} visible?
2. If the {target} is visible, is there any other object between the robot and the {target} \
that blocks the direct path to it?
3. A normalized heading change in [-1, 1] to steer toward the center of the {target}
4. The 2D bounding box of the {target} as [x1, y1, x2, y2] \
in a 0-1000 coordinate grid (top-left origin)

Important:
- Objects on the floor can block the path.
- Do not ignore low obstacles on the floor.
- A blocking object is any object the robot would likely collide with \
if it moved directly toward the {target}.

Heading definition:
- negative = turn left
- positive = turn right
- 0 = go straight
- magnitude = how strong the turn should be

Important:
- If the target is not visible in the current frame, set target_visible to false.
- If the target is not visible, set object_blocking to false.
- If the target is not visible, still return valid JSON and set bbox_2d to [0, 0, 0, 0].

Return only JSON:
{{"target_visible": true or false, "object_blocking": true or false, \
"heading_change": heading change value between -1 and 1, "bbox_2d": [x1, y1, x2, y2]}}"""

SCENE = """You are guiding a robot toward the {target}.

Determine:
1. Is the {target} visible in the image?
2. If the {target} is visible, is there any other object between the robot and the {target} \
that blocks the direct path to it?

Important:
- Objects on the floor can block the path.
- Do not ignore low obstacles on the floor.
- A blocking object is any object the robot would likely collide with \
if it moved directly toward the {target}.

Return exactly one JSON object.
Do not output any explanation or extra text.
Example valid outputs:
{{"target_visible": true, "object_blocking": true}}
{{"target_visible": true, "object_blocking": false}}
{{"target_visible": false, "object_blocking": false}}
"""

SCENE_HISTORY = """You are guiding a robot toward the {target}.

You will see {n_past} past frame(s) followed by the current frame (the last image).
Use the history to track the {target}'s recent position relative to the robot, \
but answer based on the CURRENT frame (the last image).

Determine for the current frame:
1. Is the {target} visible in the current frame?
2. If the {target} is visible, is there any other object between the robot and the {target} \
that blocks the direct path to it?

Important:
- Objects on the floor can block the path.
- Do not ignore low obstacles on the floor.
- A blocking object is any object the robot would likely collide with \
if it moved directly toward the {target}.

Return exactly one JSON object.
Do not output any explanation or extra text.
Example valid outputs:
{{"target_visible": true, "object_blocking": true}}
{{"target_visible": true, "object_blocking": false}}
{{"target_visible": false, "object_blocking": false}}
"""

TURN = """You are guiding a robot toward the {target}.

The direct path to the {target} is {path}.

Calculate a normalized heading change in [-1, 1] to steer toward the center of the {target}.

Definition:
- negative = turn left
- positive = turn right
- 0 = go straight
- magnitude = how strong the turn should be

Return only JSON:
{{"heading_change": heading change value between -1 and 1}}"""

TURN_WORD = """You are guiding a robot toward the {target}.

The direct path to the {target} is {path}.

Calculate a discrete heading change to steer toward the center of the {target}.

Definition:
- "left" = turn left
- "slight_left" = turn slightly left
- "straight" = go straight
- "slight_right" = turn slightly right
- "right" = turn right

Return only JSON:
{{"heading_change": "left" | "slight_left" | "straight" | "slight_right" | "right"}}"""

BOX = """You are guiding a robot toward the {target}.

The {target} is visible and the path is clear.

Locate the {target} in the image and output its bounding box as [x1, y1, x2, y2] \
in a 0–1000 coordinate grid (top-left origin).

Return only JSON:
{{"bbox_2d": [x1, y1, x2, y2]}}"""

BOX_HISTORY = """You are guiding a robot toward the {target}.

You will see {n_past} past frame(s) followed by the current frame (the last image).
The {target} is visible in the current frame and the path is clear.

Use the history to gauge how the robot has been approaching the {target}, \
but locate the {target} in the CURRENT frame (the last image).
Output its bounding box as [x1, y1, x2, y2] in a 0-1000 coordinate grid (top-left origin).

Return only JSON:
{{"bbox_2d": [x1, y1, x2, y2]}}"""

STOP = """You are guiding a robot toward the {target}.

The {target} is visible and the path is clear.

Decide whether the robot should stop now.

Definition:
- true = the robot is within about 1 meter of the {target} and should stop
- false = the robot is more than about 1 meter from the {target} and should keep moving

Return only JSON:
{{"stop": true or false}}"""

STOP_HISTORY = """You are guiding a robot toward the {target}.

You will see {n_past} past frame(s) followed by the current frame (the last image).
The {target} is visible in the current frame and the path is clear.

Use the history to estimate how close the robot has been getting to the {target} \
and decide whether the robot should stop now.

Definition:
- true = the robot is within about 1 meter of the {target} and should stop
- false = the robot is more than about 1 meter from the {target} and should keep moving

Return only JSON:
{{"stop": true or false}}"""

SEARCH_FRAMES = """You are guiding a robot that is searching for the {target}.

The {target} is NOT currently visible in the most recent frame.
You will see up to {n_past} past frames followed by the current frame (last image).
Use the history to reason about which direction the robot should rotate \
to bring the {target} into view. If the {target} appeared in an earlier frame on one side, \
prefer rotating toward that side.

Choose one discrete rotation command:
- "left" = rotate left (strong)
- "slight_left" = rotate slightly left
- "straight" = keep moving forward to see more of the scene
- "slight_right" = rotate slightly right
- "right" = rotate right (strong)

Return only JSON:
{{"action": "left" | "slight_left" | "straight" | "slight_right" | "right"}}"""

SEARCH_NOTES = """You are guiding a robot that is searching for the {target}, \
which is NOT currently visible.

Search memory so far:
- Directions already explored: {explored}
- The {target} was last seen toward: {last_seen}
- Landmarks observed: none

Recommend a normalized heading change in [-1, 1] to move toward the most promising \
unexplored direction, or back toward where the {target} was last seen.

Definition:
- negative = turn left
- positive = turn right
- 0 = go straight
- magnitude = how strong the turn should be

Return only JSON:
{{"heading_change": heading change value between -1 and 1}}"""
