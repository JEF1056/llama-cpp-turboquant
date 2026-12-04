#pragma once

#include <algorithm>

// Adaptive draft depth controller for MTP speculative decoding (draft-mtp-adaptive).
//
// Hysteresis state machine with a climb counter and a weighted drop-pressure
// accumulator. The depth N climbs one step after N_CLIMB(N) consecutive verifies
// that accepted every drafted token. The climb cost is low at the floor and at
// depth, high in the middle: 2 at depth 1, 4 at depth 2, 6 at depth 3, then
// 5/4/3/2 from depth 4 upward. Getting from the floor to depth 3 needs only 6
// full accepts, but pushing past 3 (where prose acceptance collapses) costs 6
// full accepts of 3-token drafts, which predictable content clears quickly and
// marginal content never does. Any miss adds (n_draft - n_accepted) to a
// drop-pressure accumulator; when it reaches depth * 5 the depth drops one step
// and the pressure resets. A near miss (n_draft-1) adds 1, a total miss adds
// n_draft, so high depths fall quickly while low depths hold. The drop budget
// scales with depth but never drops below 20, so shallow depths shed bad content
// quickly without collapsing to the floor on a few bad rounds; deep depths hold
// a little longer. At a floor >= 1 no pressure accumulates at all. When floor is
// 0 and depth drops to 0, drafting pauses with an exponential cooldown (4 -> 8 -> 16
// rounds) before probing at depth 1 so drafting resumes when predictability returns.
// The depth starts at min(max(1, --spec-draft-n-min-adaptive), n_max) and stays in
// [floor, n_max]; --spec-draft-n-max bounds the upper end of the adaptive range.
struct common_speculative_adaptive {
    int n_cur          = 0; // current adaptive draft depth N (0 means paused when floor == 0)
    int n_climb        = 0; // consecutive verifies that accepted every drafted token
    int n_drop         = 0; // accumulated drop pressure: sum of (n_draft - n_accepted)
    int n_skip         = 0; // skipped draft rounds while paused at n_cur == 0
    int probe_cooldown = 4; // rounds to skip at n_cur == 0 before probing depth 1 (4 -> 8 -> 16)

    // consecutive full accepts needed to climb one step from depth N; low at the
    // floor and at depth, high in the middle where acceptance is marginal
    static int climb_threshold(int depth) {
        switch (depth) {
            case 1: return 2;
            case 2: return 4;
            case 3: return 6;
            case 4: return 5;
            case 5: return 4;
            case 6: return 3;
            default: return 2; // depth >= 7
        }
    }

    // accumulated (n_draft - n_accepted) needed to drop one step from depth N;
    // scaled by depth, with a floor so shallow depths do not collapse too fast
    static int drop_pressure(int depth) {
        return std::max(depth * 5, 20);
    }

    // reset to max(1, n_min_adaptive), bounded by the ceiling n_max;
    // when floor == 0, fresh requests start at depth 1 and only pause after misses
    void reset(int n_max, int n_min_adaptive) {
        const int cap   = std::max(1, n_max);
        const int floor = std::max(0, n_min_adaptive);

        n_cur          = std::min(std::max(1, floor), cap);
        n_climb        = 0;
        n_drop         = 0;
        n_skip         = 0;
        probe_cooldown = 4;
    }

    // depth to draft on the next step; returns 0 while paused on cooldown, or 1 on a probe step
    int next_depth(int n_max, int n_min_adaptive) {
        const int cap   = std::max(1, n_max);
        const int floor = std::max(0, n_min_adaptive);

        if (n_cur > 0) {
            return std::min(std::max(n_cur, floor), cap);
        }
        if (floor > 0) {
            n_cur = std::min(floor, cap);
            return n_cur;
        }
        if (++n_skip > probe_cooldown) {
            n_skip = 0;
            return 1;
        }
        return 0;
    }

    // feed one verification result: n_draft is the number of tokens this
    // implementation drafted, n_accepted the number the target accepted
    void update(int n_draft, int n_accepted, int n_max, int n_min_adaptive) {
        if (n_draft <= 0) {
            return;
        }

        const int cap   = std::max(1, n_max);
        const int floor = std::max(0, n_min_adaptive);

        if (n_accepted == n_draft) {
            n_drop = 0;

            if (n_cur == 0) {
                // probe succeeded: resume at depth 1 and reset cooldown
                n_cur          = 1;
                n_climb        = 0;
                n_skip         = 0;
                probe_cooldown = 4;
            } else if (n_cur < cap && ++n_climb >= climb_threshold(n_cur)) {
                // full acceptance: reset the drop pressure, accumulate the climb streak
                n_cur++;
                n_climb = 0;
            }
        } else {
            n_climb = 0;

            if (n_cur == 0) {
                // probe missed: remain paused and double cooldown up to 16
                n_drop         = 0;
                n_skip         = 0;
                probe_cooldown = std::min(probe_cooldown * 2, 16);
            } else if (n_cur > floor) {
                // any miss adds (n_draft - n_accepted) to the drop pressure; drop one
                // step when the accumulated pressure reaches the depth-scaled budget
                n_drop += n_draft - n_accepted;
                if (n_drop >= drop_pressure(n_cur)) {
                    n_cur--;
                    n_drop = 0;
                    if (n_cur == 0) {
                        n_skip         = 0;
                        probe_cooldown = 4;
                    }
                }
            }
        }
    }
};
