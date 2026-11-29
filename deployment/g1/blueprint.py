"""Default rerun layout: all camera streams on top, 3D world + slab in the middle, plots in tabs below."""
import rerun.blueprint as rrb


def default_blueprint() -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(                                                     # every camera stream
                rrb.Spatial2DView(name="head rgb", origin="obs/cam", contents=["obs/cam/rgb", "obs/cam/rgb/**"]),
                rrb.Spatial2DView(name="head depth", origin="obs/cam", contents=["obs/cam/depth"]),
                rrb.Spatial2DView(name="external rgb (GM461)", origin="world/box/ext_cam", contents=["world/box/ext_cam/rgb"]),
                rrb.Spatial2DView(name="external depth (GM461)", origin="ext/depth"),
            ),
            rrb.Horizontal(
                rrb.Spatial3DView(name="world (box frame)", origin="world"),
                rrb.Spatial3DView(name="3D (torso frame)", origin="obs", contents=["obs/lidar", "obs/cam/**", "obs/torso", "obs/box/**", "obs/box_depth/**"]),
                rrb.Vertical(
                    rrb.Spatial2DView(name="slab height map (fused)", origin="slab/fused_heightmap"),
                    rrb.TextLogView(name="log", contents=["log", "act/info"]),
                    row_shares=[2, 1],
                ),
                column_shares=[3, 2, 1.5],
            ),
            rrb.Tabs(
                rrb.Horizontal(
                    rrb.TimeSeriesView(name="slab top (cm, fused vs external)", contents=["stats/slab/top_cm", "stats/ext/slab_top_cm"]),
                    rrb.TimeSeriesView(name="slab offset (cm) / yaw", contents=["stats/slab/offset_cm", "stats/slab/yaw_deg"]),
                    rrb.TimeSeriesView(name="slab sources (head, ext)", contents=["stats/slab/sources"]),
                    rrb.TimeSeriesView(name="external lag / proc (ms)", contents=["stats/ext/lag_ms"]),
                    rrb.TimeSeriesView(name="walk: pose / vel", contents=["world/robot/xy", "act/vel", "world/fix_fresh", "world/sigma"]),
                    name="world model",
                ),
                rrb.Horizontal(
                    rrb.TimeSeriesView(name="arm q (obs)", contents=["obs/joints/q/left_arm", "obs/joints/q/right_arm"]),
                    rrb.TimeSeriesView(name="arm target / err", contents=["act/arm_q", "act/arm_err"]),
                    rrb.TimeSeriesView(name="hands", contents=["obs/hand/**", "act/hand/**"]),
                    name="arms + hands",
                ),
                rrb.Horizontal(
                    rrb.TimeSeriesView(name="legs + waist q", contents=["obs/joints/q/left_leg", "obs/joints/q/right_leg", "obs/joints/q/waist"]),
                    rrb.TimeSeriesView(name="tau", contents=["obs/joints/tau/**"]),
                    rrb.TimeSeriesView(name="imu", contents=["obs/imu/rpy", "obs/imu/gyro"]),
                    rrb.TimeSeriesView(name="weight / sent / temp", contents=["act/weight", "act/sent", "obs/motor_temp_max"]),
                    name="legs + imu",
                ),
            ),
            row_shares=[2, 3, 2],
        ),
        collapse_panels=True,
    )
