# Lane Detection Code Explanation Video Script

Estimated duration: 10-12 minutes

## Intro

Hello everyone. In this video, I am going to explain the lane detection code used in this vehicle monitoring project.

Before we start, I want to clarify one important thing. In many computer vision projects, lane detection means detecting painted lane markings directly from the road image using edge detection, thresholding, or segmentation. That is not what this code is doing.

In this project, the lane module works at a higher level. Vehicles are detected first, then tracked across frames, and only after that the system decides which lane each vehicle belongs to. So this is better described as lane assignment, lane direction analysis, lane-change detection, and wrong-way detection.

That distinction is really important, because it helps us understand why this code is structured the way it is.

## Full Pipeline Context

To understand the lane code properly, we first need to place it inside the full pipeline.

In `main.py`, the video frame does not go straight into lane logic. The processing order is:

1. The frame goes into the bilateral texture attention detector.
2. The moving vehicle regions are passed into the classifier.
3. The detections are sent into the IOU-based tracker.
4. The confirmed tracks are passed into the lane manager.

So the lane code depends on the tracker. It is not reading raw pixels and it is not searching for white road lines. It receives a list of tracked vehicles that already have bounding boxes, labels, and position history.

That is why in `main.py`, after `active_tracks = tracker.update(detections)`, the next major step is `lane_mgr.update(active_tracks, frame_idx)`.

This tells us something very important about the architecture: the lane manager is a behavior-analysis layer built on top of tracking.

## Lane Configuration

Now let us move to `config.py`, because the lane system is heavily controlled from there.

The first setting is `LANE_COUNT`. In this project it is set to `2`, which means the frame can be divided into two vertical lane regions from left to right.

Then we have `LANE_MIN_VOTES`, which controls how many motion observations are needed before the lane direction is considered reliable.

Next, we have `LANE_DIRECTION_OVERRIDE`. This is optional. If we already know the direction of a lane, we can force it manually. For example, lane 1 could always be `up` and lane 2 could always be `down`.

Another useful setting is `LANE_POLYGONS`. This is especially important when the road has perspective distortion. If the camera is mounted at an angle, straight vertical strips may not match the actual road shape. In that case, each lane can be defined as a polygon using four points.

Finally, two feature flags control advanced behavior:

- `LANE_CHANGE_DETECTION`
- `WRONG_WAY_DETECTION`

And the wrong-way logic also uses `WRONG_WAY_MIN_FRAMES`, which avoids false alerts by requiring abnormal motion to continue for multiple frames before raising an event.

## Main Classes in `lane_detector.py`

The lane module is mainly built around two classes:

- `Lane`
- `LaneManager`

The `Lane` class represents one lane region and stores its state.

The `LaneManager` class owns all lanes and updates them every frame using the active tracked vehicles.

This separation is clean and practical. One class represents individual lane behavior, and the other handles the overall system logic.

## Lane Object Responsibilities

Let us start with the `Lane` class.

Each lane stores:

- a lane ID
- geometry information
- direction votes
- per-class crossing counts
- total upward and downward counts
- lane-change count
- active vehicle IDs
- wrong-way streak state

Geometry can be stored in two ways.

If the project uses simple vertical lanes, the lane is represented by `x_start` and `x_end`.

If the project uses a polygon lane, the points are stored in `_poly_pts` as a NumPy array.

This flexible design is very useful because it allows the same logic to work for both simple and perspective-based road scenes.

## How a Vehicle Is Assigned to a Lane

The core geometric method is `contains_point(cx, cy)`.

If a lane is polygon-based, the code uses `cv2.pointPolygonTest()` to check whether the vehicle center lies inside the polygon.

If the lane is strip-based, the code simply checks whether the x-coordinate of the center lies between `x_start` and `x_end`.

This means the lane decision is based on the center point of the tracked vehicle, not the full bounding box.

That is a smart design choice because the center point is stable and easy to compare. It also avoids messy cases where a large bounding box overlaps multiple lanes.

## Lane Direction Inference

One of the most interesting parts of this module is that a lane can learn its traffic direction automatically.

Each `Lane` object maintains a vote dictionary:

- `up`
- `down`

Whenever a tracked vehicle has a valid direction estimate, the lane receives a vote through `add_vote(direction)`.

The `direction` property then decides the final lane direction.

The logic works like this:

1. If a manual override exists, use that immediately.
2. Otherwise, wait until the total number of votes reaches `LANE_MIN_VOTES`.
3. If at least 60 percent of the votes are `up`, the lane is labeled `up`.
4. If 40 percent or less of the votes are `up`, the lane is labeled `down`.
5. If the votes are too mixed, the lane remains undecided.

This is a very good example of defensive design. The code does not force an early decision. It waits until enough traffic behavior has been observed.

That prevents noisy or unstable labels during the startup phase.

## Where Vehicle Direction Comes From

Now the natural question is: how does the vehicle itself know whether it is moving up or down?

That logic is in `vehicle_tracker.py`.

Each `VehicleTrack` stores the center position history in `cx_history` and `cy_history`.

The method `estimate_direction()` compares recent vertical movement. If the y-value is decreasing, the vehicle is going `up`. If the y-value is increasing, the vehicle is going `down`.

In image coordinates, smaller y means higher on the frame, and larger y means lower on the frame.

So the entire lane direction system depends on stable object tracking over time. Without tracking history, the lane module would have no reliable motion information.

## Role of the Tracker in Counting

The tracker is also responsible for line crossing detection.

It uses:

- `crossed_up()`
- `crossed_down()`

These methods check whether a confirmed vehicle has crossed the configured counting lines.

When a crossing happens, the track sets flags such as `counted_up` or `counted_down`.

This matters because the lane manager does not independently decide line crossings. Instead, it reads those flags and then adds the crossing to the correct lane.

So the tracker answers the question "Did this vehicle cross a line?" and the lane manager answers the question "In which lane should that crossing be counted?"

## `LaneManager.__init__()`

Now let us move to the `LaneManager`.

During initialization, the manager reads:

- `LANE_DIRECTION_OVERRIDE`
- `LANE_POLYGONS`
- `LANE_COUNT`

If polygon lanes are defined, it creates one `Lane` object for each polygon.

Otherwise, it divides the frame width into equal vertical strips.

The manager also creates a few internal structures:

- `_counted_up_ids`
- `_counted_down_ids`
- `_prev_lane`

The first two are used to avoid duplicate per-lane counting.

The `_prev_lane` dictionary is used for lane-change detection. It remembers the last confirmed lane of each tracked vehicle.

## The Core Logic: `LaneManager.update()`

This is the most important method in the file, because it runs once per frame.

Here is the flow.

First, the manager clears `active_ids` for every lane.

Then it loops through all confirmed active tracks.

For each track:

1. It gets the center point using `track.get_center()`.
2. It finds the matching lane using `_lane_for_point(cx, cy)`.
3. If no lane matches, it sets `track.lane_id = -1`.
4. If a lane matches, it assigns `track.lane_id` to that lane.
5. It adds the track ID to `lane.active_ids`.

This gives every tracked vehicle a live lane identity.

## Voting and Per-Lane Counting

After lane assignment, the manager checks the track's direction using `track.estimate_direction()`.

If a direction exists, that vote is added to the lane.

Then the code handles per-lane crossing statistics.

If the track already crossed the upward counting line and has not yet been counted for that lane, the manager calls `lane.add_crossing('up', track.label)`.

The same logic exists for downward crossings.

This updates both total counts and class-specific counts inside the lane.

The deduplication sets are important here. They make sure one vehicle is counted only once per direction, even if it stays visible in the scene for many more frames.

## Lane-Change Detection

The next part is lane-change detection.

If lane-change detection is enabled, the manager looks up the previous lane for the current track from `_prev_lane`.

If the previous lane exists and it is different from the current lane, the code creates a `LaneChangeEvent`.

That event stores:

- frame index
- track ID
- vehicle label
- previous lane
- new lane

The current lane's `change_count` is also incremented.

After that, the manager updates `_prev_lane[track.id]` to the current lane.

This is a simple but effective strategy. It does not require complicated trajectory modeling. It just watches whether the confirmed lane identity changes over time.

## Wrong-Way Detection

Wrong-way detection is a little more careful.

The code only performs this check when:

- wrong-way detection is enabled
- the vehicle direction is known
- the lane direction is known

If the vehicle direction does not match the lane direction, the lane treats it as suspicious motion.

But instead of firing an alert immediately, the lane calls `tick_wrong_way(track_id, is_wrong)`.

That method tracks how many consecutive frames the same vehicle has been moving against the expected lane direction.

Only when the streak reaches `WRONG_WAY_MIN_FRAMES` does the code emit a `WrongWayEvent`.

This is excellent for reducing false positives. A car may wobble, slow down, or slightly reverse for a moment. The streak system prevents those brief motions from being treated as true wrong-way driving.

The code also writes a boolean flag back onto the track with `track.wrong_way`, so the visualization layer can highlight it on screen.

## Visualization

The lane logic becomes much easier to understand when we look at `visualizer.py`.

The `draw_lanes()` function draws lane overlays, direction banners, and per-lane count badges.

If a lane direction is known, the lane gets a color theme and a direction label.

At the bottom of each lane, the system shows the upward and downward counts.

If lane changes happened, a small lane-change badge is also drawn.

Then `draw_tracks()` shows each tracked vehicle box, track ID, lane number, and movement arrow.

If wrong-way motion is active, the track is highlighted and a clear `WRONG WAY` banner appears.

So the visualizer is basically showing the internal decisions made by `LaneManager` in real time.

## Why This Design Works Well

This design works well because it breaks the problem into manageable layers.

The attention detector finds motion.
The classifier identifies the vehicle type.
The tracker keeps object identity across frames.
And the lane manager adds road-context intelligence.

That makes the lane module lightweight and practical for fixed-camera traffic scenes.

It also means the lane system is easier to tune. If lane boundaries are wrong, we adjust configuration. If direction is unstable, we change vote thresholds. If wrong-way alerts are too sensitive, we increase `WRONG_WAY_MIN_FRAMES`.

## Limitations

Of course, this approach also has limitations.

Because lane boundaries are predefined, it assumes the camera is fixed and the road geometry is known in advance.

If the camera moves, or if lane geometry changes significantly, the lane regions will become inaccurate.

Also, because lane assignment is based on the object center, a very large vehicle near a boundary may occasionally flip lanes depending on the scene.

So this is not a universal lane understanding system. It is a practical monitoring solution for stable traffic videos.

## Conclusion

To summarize, the lane detection code in this project is really a lane analysis module.

It does four main things:

1. Assigns each tracked vehicle to a lane.
2. Learns or applies the normal direction of traffic in that lane.
3. Maintains per-lane crossing statistics.
4. Detects lane changes and wrong-way driving.

So if you are presenting this project, a very accurate way to describe it would be:

"This module does lane-based vehicle behavior analysis using tracked object centers and predefined lane regions."

That description is much more precise than simply calling it line-based lane detection.

Thank you for watching. In the next part, you could continue by explaining the tracker, the wrong-way alert system, or the attention-based detection module that feeds the whole pipeline.
