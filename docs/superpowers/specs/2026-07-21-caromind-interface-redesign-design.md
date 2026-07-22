# CaroMind Interface Redesign

## Design read

CaroMind is a Pygame desktop game for players who want a polished Caro match with optional AI insight. The redesign keeps the existing dark identity and coral accent, moves the warm board to the center of attention, and treats analysis as progressive disclosure rather than the main event.

Design dials are `DESIGN_VARIANCE 6`, `MOTION_INTENSITY 4`, and `VISUAL_DENSITY 5`.

## Existing-state audit

- The application is a Pygame desktop client with a display-independent game engine.
- `BoardGeometry.cell_center()` already uses half-cell offsets, but `BoardRenderer._draw_grid()` draws `N` lines through those centers. This makes correctly centered pieces appear to sit on intersections.
- Heatmap rectangles are calculated privately in the renderer, so geometry is not yet the single source of truth.
- The UI uses a large bordered analytics panel and four equal selectors above the status, producing an AI lab or dashboard hierarchy.
- The current palette, warm board, coral accent, game modes, selectors, actions, heatmap, and AI decision data are worth preserving.
- The game rules, AI coordinate order, search behavior, and match logging must remain unchanged.

## Geometry architecture

`BoardGeometry` owns all board-space conversion. It exposes cell bounds, cell centers, pointer mapping, board containment, and boundary line coordinates. The renderer never recomputes cell rectangles. A board with size `N` draws `N + 1` horizontal and vertical boundary lines.

The game snapshot exposes the winning cells computed from the last move. The renderer uses the same cell centers for pieces, hover preview, last-move state, winning cells, and the winning line. Heatmap fills use `cell_rect()`.

## Visual system

- Page theme: locked dark shell with a warm sand board.
- Accent: one coral family for primary actions, focus, last move, and semantic emphasis.
- Shapes: 16 px outer containers, 10 px controls, compact rounded interactive states.
- Typography: a condensed system-display stack with tabular numeric treatment for metrics.
- Motion: 180-220 ms piece entry, button press, disclosure transition, and a restrained AI-thinking pulse. Reduced-motion disables nonessential animation.
- No glow, neon, decorative gradients, or repeated floating cards.

## Layout

At desktop widths, the board occupies the flexible left column and the control rail remains narrow. At narrow widths, the board sits above a compact control panel. The board always stays square. Analytics is collapsed by default and expands in place.

The sidebar order is match status, setup, actions, and AI analysis. Restart is the only primary action. Undo, pause, heatmap, and analysis use secondary or quiet treatments.

## States and interaction

The status area distinguishes a human turn, AI thinking, paused play, wins, draw, and restart feedback. Board input is disabled whenever the controller does not report a human turn. Empty playable cells show a piece preview. Occupied cells, AI turns, and terminal matches do not accept placement.

Winning cells receive a readable highlight and a line through their centers. The last move uses a cell-level marker that does not obscure the piece. Heatmap remains behind pieces at restrained opacity.

## Verification

Geometry tests cover all four corners, half-open pointer bounds, cell rectangles, line count, overlay alignment, resize invariance, and winning endpoints. Pygame smoke tests cover desktop and narrow layout, controls, modes, AI scheduling, undo, restart, and heatmap. Final verification includes the full test suite, compilation, deterministic screenshot generation, and visual inspection of desktop and narrow captures.
