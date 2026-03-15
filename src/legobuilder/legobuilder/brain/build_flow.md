# Build Flow

## Top-Level Loop

```mermaid
flowchart TD
    IDLE[Idle at Q_READY] --> DET{Blocks detected<br/>in pile?}
    DET -- No --> CHOMP[Idle chomp animation]
    CHOMP --> DET
    DET -- Yes, first time --> SCAN0[Initial structure scan]
    SCAN0 --> DET
    DET -- Yes --> SEL[Select target block]
    SEL --> GRASP[Phase 1: Grasp]
    GRASP --> VALIDATE[Grip validation]
    VALIDATE --> APPROACH[Phase 2: Approach]
    APPROACH --> PLACE[Phase 3: Place]
    PLACE --> VERIFY{Placement<br/>verification?}
    VERIFY -- Yes --> SCANV[Scan structure]
    SCANV --> NEXT
    VERIFY -- No --> CONFIRM[Confirm placement]
    CONFIRM --> NEXT{More blocks<br/>to place?}
    NEXT -- Yes --> DET
    NEXT -- No --> DONE[Build complete]
```

## Block Selection

```mermaid
flowchart TD
    START[Pile detections] --> FILT[Filter: x > PILE_X_MIN,<br/>reachable, valid block type]
    FILT --> MATCH[Match to next target<br/>cell's block type]
    MATCH --> SORT[Sort candidates]
    SORT --> P1["1. Fewest face connections<br/>(prefer isolated)"]
    P1 --> P2["2. Closest to robot base"]
    P2 --> PICK[Pick top candidate]
```

## Phase 1: Grasp

```mermaid
flowchart TD
    PG[plan_grasp] --> ABOVE[Move above block]
    ABOVE --> DESC[Descend to block]
    DESC --> CLOSE[Close gripper]
    CLOSE --> LIFT[Lift block]
    LIFT --> SEP{Block has<br/>connections?}
    SEP -- Yes --> SEPTRAJ[Separation trajectory<br/>to break connections]
    SEPTRAJ --> GC
    SEP -- No --> GC{Visual grip<br/>check enabled?}
    GC -- Yes --> VCHECK[Request grip check<br/>from detector]
    VCHECK --> QUALITY{Grip quality?}
    QUALITY -- GOOD --> CONN
    QUALITY -- NO_FRAME --> CONN
    QUALITY -- DIAGONAL/PARTIAL/HIGH --> BAD[handle_bad_grip:<br/>rotate wrist 45 deg]
    QUALITY -- LOW --> LOW[handle_low_grip:<br/>nudge 1cm outward]
    BAD --> RETRY{Retries<br/>left?}
    LOW --> RETRY
    RETRY -- Yes --> REGRIP[Plan regrip trajectory]
    REGRIP --> CLOSE
    RETRY -- No --> ABORT[Abort to Q_READY,<br/>rescan]
    QUALITY -- timeout --> CONN
    GC -- No --> CONN{Connection<br/>detection?}
    CONN -- Yes --> CONNCHECK
    CONN -- No --> P2A[Proceed to Phase 2]

    subgraph Connection Detection
        CONNCHECK[Move to Q_CONNECTION_CHECK] --> REQCONN[Request connection check]
        REQCONN --> NEAR{nearby_count?}
        NEAR -- "> 1" --> DROP[Drop connected blocks,<br/>return to Q_READY]
        NEAR -- "<= 1" --> P2A
        NEAR -- timeout --> P2A
    end
```

## Phase 2: Approach

```mermaid
flowchart TD
    START[proceed_to_approach] --> MATE[Get horizontal mating<br/>faces of target cell]
    MATE --> ROLL[Compute placement roll<br/>to avoid face obstruction]
    ROLL --> RAISED[Raised approach to<br/>above target cell]
    RAISED --> FINAL[Final approach to<br/>target cell position]
    FINAL --> P3[Proceed to Phase 3]
```

## Phase 3: Place

```mermaid
flowchart TD
    START[plan_placement] --> LOWER[Lower block onto cell]
    LOWER --> RELEASE[Open gripper]
    RELEASE --> RETREAT[Retreat upward]
    RETREAT --> SCAN{Placement<br/>verification?}
    SCAN -- Yes --> SSCAN[Scan structure]
    SSCAN --> RESULT{Scan result}
    RESULT --> REBUILD[Rebuild placed_grid<br/>from detections]
    REBUILD --> NEXT[Set next target cell<br/>and block type]
    SCAN -- No --> CONFIRM[confirm_block_placed]
    CONFIRM --> ADVANCE[Advance to next<br/>block in queue]
```

## Recovery Flows

```mermaid
stateDiagram-v2
    [*] --> Executing

    Executing --> ContactRecovery: manipulator/contact
    Executing --> GripFailureRecovery: manipulator/grip_failure

    ContactRecovery --> LiftInPlace: clear build state
    LiftInPlace --> ReturnToReady
    ReturnToReady --> [*]: rescan

    GripFailureRecovery --> ClearState: GRIP_FAILURE_RECOVERY on
    ClearState --> LiftInPlace2: lift in place
    LiftInPlace2 --> ReturnToReady2: return to Q_READY
    ReturnToReady2 --> [*]: rescan

    state GripCheckRecovery {
        BadGrip --> RotateWrist45: retry <= max
        RotateWrist45 --> Regrip
        BadGrip --> AbortToReady: retries exhausted

        LowGrip --> NudgeOutward1cm: retry <= max
        NudgeOutward1cm --> Regrip
        LowGrip --> AbortToReady: retries exhausted
    }
```

## Full State Machine

```mermaid
stateDiagram-v2
    [*] --> idle

    idle --> scan: first detection (initial scan)
    idle --> grasp: block selected

    grasp --> grip_check: VISUAL_GRIP_CHECK on
    grasp --> grip_connection_detection: grip check off, CONNECTION_DETECTION on
    grasp --> approach: both off
    grasp --> clearing_drop: clearing grasp

    grip_check --> grip_connection_detection: grip GOOD
    grip_check --> grasp: bad/low grip retry
    grip_check --> idle: retries exhausted (abort)

    grip_connection_detection --> approach: nearby <= 1
    grip_connection_detection --> connection_drop: nearby > 1

    approach --> place: approach complete

    place --> scan: PLACEMENT_VERIFICATION on
    place --> idle: confirm and advance

    scan --> idle: scan result processed

    clearing_drop --> idle: return to Q_READY
    connection_drop --> idle: return to Q_READY

    note right of idle: Also handles:\n- contact → clear + Q_READY\n- grip_failure → clear + Q_READY
```

## Node Communication

```
┌──────────┐    contour_info     ┌───────┐   trajectory_command   ┌─────────────┐
│          │ ──────────────────► │       │ ──────────────────────► │             │
│ Detector │    grip_check_resp  │ Brain │   ik_request           │ Manipulator │
│          │ ──────────────────► │       │ ──────────────┐        │             │
│          │    conn_check_resp  │       │               │        │             │
│          │ ──────────────────► │       │               ▼        │             │
│          │                     │       │         ┌──────────┐   │             │
│          │ ◄── grip_check_req  │       │         │IK Solver │   │             │
│          │ ◄── conn_check_req  │       │ ◄───────┤          │   │             │
│          │ ◄── worldmap_req    │       │  ik_resp└──────────┘   │             │
│          │                     │       │                        │             │
│          │                     │       │ ◄── trajectory_complete│             │
│          │                     │       │ ◄── contact            │             │
│          │                     │       │ ◄── grip_failure       │             │
└──────────┘                     └───────┘                        └─────────────┘
```
