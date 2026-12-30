from collections import deque
import heapq
import time
from typing import List, Optional, Tuple

from cell import Cell
from game_action import GameAction
from game_state import GameState

DIRECTIONS = (
    (-1, 0, "up"),
    (1, 0, "down"),
    (0, -1, "left"),
    (0, 1, "right"),
)
BUTTON_TYPES = ("button", "push-button", "push_button")


class StateSolver:
    """
    Solver compacto con A* (macro-pasos + estados inmutables hashables).
    No poda rocas en esquinas para no descartar soluciones donde toca
    estacionar una roca en una esquina para pasar.
    """

    def __init__(
        self,
        initial_grid: List[List[Optional[Cell]]],
        initial_player_pos: Tuple[int, int],
        button_door_map: Optional[dict] = None,
    ):
        self.rows = len(initial_grid)
        self.cols = len(initial_grid[0])

        walls = set()
        falls = set()
        buttons = set()
        metal_doors = set()
        ladder_pos = None
        ladder_open = False

        rocks = set()
        filled_falls = set()
        diamonds = set()
        keys = set()
        doors = set()
        spikes = set()
        spikes_up = set()

        for r in range(self.rows):
            for c in range(self.cols):
                cell = initial_grid[r][c]
                pos = (r, c)
                if cell is None:
                    walls.add(pos)
                    continue
                ct = cell.cell_type
                if ct == "fall":
                    falls.add(pos)
                elif ct == "rock-in-fall":
                    falls.add(pos)
                    filled_falls.add(pos)
                elif ct in BUTTON_TYPES:
                    buttons.add(pos)
                elif ct == "rock-in-button":
                    buttons.add(pos)
                    rocks.add(pos)
                elif ct == "metal-door":
                    metal_doors.add(pos)
                elif ct == "ladder":
                    ladder_pos = pos
                elif ct == "ladder-open":
                    ladder_pos = pos
                    ladder_open = True
                elif ct == "rock":
                    rocks.add(pos)
                elif ct == "diamond":
                    diamonds.add(pos)
                elif ct == "key":
                    keys.add(pos)
                elif ct == "door":
                    doors.add(pos)
                elif ct == "spike":
                    spikes.add(pos)
                elif ct == "spike-up":
                    spikes_up.add(pos)

        self.walls = frozenset(walls)
        self.falls = frozenset(falls)
        self.buttons = frozenset(buttons)
        self.metal_doors = frozenset(metal_doors)
        self.ladder_pos = ladder_pos
        self.ladder_open = ladder_open
        self.button_door_map = {
            tuple(b): frozenset(tuple(d) for d in ds)
            for b, ds in (button_door_map or {}).items()
        }
        self.initial_grid = initial_grid
        self.initial_player_pos = (int(initial_player_pos[0]), int(initial_player_pos[1]))

        self.initial_state = (
            self.initial_player_pos,       # player_pos
            0,                             # keys_held
            frozenset(rocks),              # rocks
            frozenset(filled_falls),       # filled_falls
            frozenset(diamonds),           # diamonds
            frozenset(keys),               # keys
            frozenset(doors),              # doors
            frozenset(spikes),             # spikes (sin activar)
            frozenset(spikes_up),          # spikes_up (activados, bloquean)
        )

    def _in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.rows and 0 <= c < self.cols

    def _open_metal_doors(self, rocks: frozenset) -> frozenset:
        pressed = rocks & self.buttons
        if not pressed:
            return frozenset()
        # Con 0 o 1 puerta metalica, el boton abre directamente esa puerta.
        if len(self.metal_doors) <= 1:
            return self.metal_doors
        # Con multiples puertas metalicas, solo abrimos las puertas ya descubiertas
        # en button_door_map (nunca asumimos que un boton abre todas).
        opened = set()
        for b in pressed:
            if b in self.button_door_map:
                opened.update(self.button_door_map[b])
        return frozenset(opened)

    def _is_metal_open(self, rocks: frozenset) -> bool:
        return len(self._open_metal_doors(rocks)) == len(self.metal_doors) if self.metal_doors else True

    def _is_free_for_walk(self, pos, state_sets) -> bool:
        r, c = pos
        if not self._in_bounds(r, c) or pos in self.walls:
            return False
        rocks, filled_falls, diamonds, keys, doors, spikes, spikes_up, open_metals, keys_held = state_sets
        if pos in rocks or pos in spikes_up or pos in doors:
            return False
        # Solo se puede cargar una llave a la vez: si ya lleva llave, puede cruzar
        # encima de otra llave sin interactuar con ella.
        if pos in diamonds or (pos in keys and keys_held == 0) or pos in spikes:
            return False
        if pos in self.falls and pos not in filled_falls:
            return False
        if pos in self.metal_doors and pos not in open_metals:
            return False
        if pos == self.ladder_pos:
            return False
        return True

    def _is_free_for_rock(self, pos, state_sets) -> bool:
        r, c = pos
        if not self._in_bounds(r, c) or pos in self.walls:
            return False
        rocks, filled_falls, diamonds, keys, doors, spikes, spikes_up, open_metals, keys_held = state_sets
        if pos in rocks or pos in spikes_up or pos in doors:
            return False
        if pos in keys:
            return False
        if pos in self.metal_doors and pos not in open_metals:
            return False
        if pos == self.ladder_pos:
            return False
        # Terreno vacio, fall (sin llenar o lleno), boton o metal-door abierta
        return True

    def _reconstruct_dirs(self, parent: dict, target: Tuple[int, int]) -> List[str]:
        dirs = []
        cur = target
        while parent[cur] is not None:
            prev, d_name = parent[cur]
            dirs.append(d_name)
            cur = prev
        dirs.reverse()
        return dirs

    def _walk_bfs(self, player_pos, state_sets):
        """BFS sobre celdas libres caminables desde player_pos."""
        parent = {player_pos: None}
        queue = deque([player_pos])
        while queue:
            r, c = queue.popleft()
            for dr, dc, d_name in DIRECTIONS:
                nr, nc = r + dr, c + dc
                npos = (nr, nc)
                if npos in parent:
                    continue
                if self._is_free_for_walk(npos, state_sets):
                    parent[npos] = ((r, c), d_name)
                    queue.append(npos)
        return parent

    def _heuristic(self, state) -> float:
        player_pos, keys_held, rocks, filled_falls, diamonds, keys, doors, spikes, spikes_up = state
        metal_open = self._is_metal_open(rocks)

        h = len(diamonds) * 100.0
        h += len(doors) * 20.0
        if self.metal_doors and not metal_open:
            h += 35.0
            if self.buttons and rocks:
                min_rb = min(
                    abs(rr - br) + abs(rc - bc)
                    for rr, rc in rocks
                    for br, bc in self.buttons
                )
                h += min_rb * 2.0
        if diamonds:
            pr, pc = player_pos
            min_d = min(abs(pr - dr) + abs(pc - dc) for dr, dc in diamonds)
            h += min_d
        elif self.ladder_pos is not None:
            pr, pc = player_pos
            lr, lc = self.ladder_pos
            h += abs(pr - lr) + abs(pc - lc)
        return h

    def _expand(self, state):
        """Genera (next_state, action_type, coords, dirs) desde un estado."""
        player_pos, keys_held, rocks, filled_falls, diamonds, keys, doors, spikes, spikes_up = state
        open_metals = self._open_metal_doors(rocks)
        state_sets = (rocks, filled_falls, diamonds, keys, doors, spikes, spikes_up, open_metals, keys_held)

        parent = self._walk_bfs(player_pos, state_sets)
        reachable = list(parent.keys())

        # Si el jugador esta parado en un spike, se activa al salir de esa casilla
        def trigger_if_spike(pos, cur_spikes, cur_spikes_up):
            if pos in cur_spikes:
                return cur_spikes - {pos}, cur_spikes_up | {pos}
            return cur_spikes, cur_spikes_up

        # 1. Revisar victoria: llegar a la escalera sin diamantes restantes
        if not diamonds and self.ladder_pos is not None:
            for r, c in reachable:
                for dr, dc, d_name in DIRECTIONS:
                    if (r + dr, c + dc) == self.ladder_pos:
                        dirs = self._reconstruct_dirs(parent, (r, c)) + [d_name]
                        new_spikes, new_spikes_up = trigger_if_spike(player_pos, spikes, spikes_up)
                        ns = (
                            self.ladder_pos, keys_held, rocks, filled_falls,
                            diamonds, keys, doors, new_spikes, new_spikes_up
                        )
                        yield ns, "go_ladder", self.ladder_pos, dirs
                        return

        # 2. Recoger objetos / abrir puertas / activar spikes adyacentes a celdas alcanzables
        seen_targets = set()
        for r, c in reachable:
            for dr, dc, d_name in DIRECTIONS:
                npos = (r + dr, c + dc)
                if npos in seen_targets or npos in rocks:
                    continue
                if npos in diamonds:
                    seen_targets.add(npos)
                    dirs = self._reconstruct_dirs(parent, (r, c)) + [d_name]
                    new_spikes, new_spikes_up = trigger_if_spike(player_pos, spikes, spikes_up)
                    ns = (
                        npos, keys_held, rocks, filled_falls,
                        diamonds - {npos}, keys, doors, new_spikes, new_spikes_up
                    )
                    yield ns, "get_diamond", npos, dirs
                elif npos in keys and keys_held == 0:
                    seen_targets.add(npos)
                    dirs = self._reconstruct_dirs(parent, (r, c)) + [d_name]
                    new_spikes, new_spikes_up = trigger_if_spike(player_pos, spikes, spikes_up)
                    ns = (
                        npos, 1, rocks, filled_falls,
                        diamonds, keys - {npos}, doors, new_spikes, new_spikes_up
                    )
                    yield ns, "get_key", npos, dirs
                elif npos in doors and keys_held > 0:
                    seen_targets.add(npos)
                    dirs = self._reconstruct_dirs(parent, (r, c)) + [d_name]
                    new_spikes, new_spikes_up = trigger_if_spike(player_pos, spikes, spikes_up)
                    ns = (
                        npos, keys_held - 1, rocks, filled_falls,
                        diamonds, keys, doors - {npos}, new_spikes, new_spikes_up
                    )
                    yield ns, "open_door", npos, dirs
                elif npos in spikes:
                    seen_targets.add(npos)
                    dirs = self._reconstruct_dirs(parent, (r, c)) + [d_name]
                    new_spikes, new_spikes_up = trigger_if_spike(player_pos, spikes, spikes_up)
                    ns = (
                        npos, keys_held, rocks, filled_falls,
                        diamonds, keys, doors, new_spikes, new_spikes_up
                    )
                    yield ns, "go_spike", npos, dirs

        # 3. Empujar cualquier roca alcanzable 1 casilla en cualquier direccion libre
        # (no se podan esquinas: a veces toca estacionar una roca en una esquina para pasar)
        for rr, rc in rocks:
            for dr, dc, d_name in DIRECTIONS:
                push_from = (rr - dr, rc - dc)
                new_rock = (rr + dr, rc + dc)
                if push_from not in parent:
                    continue
                if not self._is_free_for_rock(new_rock, state_sets):
                    continue
                dirs = self._reconstruct_dirs(parent, push_from) + [d_name]
                # Al empujar desde push_from (si era spike) o salir de player_pos (si era spike)
                new_spikes, new_spikes_up = trigger_if_spike(player_pos, spikes, spikes_up)
                new_spikes, new_spikes_up = trigger_if_spike(push_from, new_spikes, new_spikes_up)

                new_rocks = rocks - {(rr, rc)}
                new_filled = filled_falls
                # La roca NO recoge el diamante al pasar por encima: el jugador lo
                # recoge cuando pisa la casilla (rr, rc) al seguir empujando.
                new_diamonds = diamonds - {(rr, rc)} if (rr, rc) in diamonds else diamonds
                if new_rock in self.falls and new_rock not in filled_falls:
                    new_filled = filled_falls | {new_rock}
                else:
                    new_rocks = new_rocks | {new_rock}

                ns = (
                    (rr, rc), keys_held, new_rocks, new_filled,
                    new_diamonds, keys, doors, new_spikes, new_spikes_up
                )
                yield ns, "push_rock", new_rock, dirs

    def _heuristic_button(self, state) -> float:
        """Heuristica enfocada en la fase de abrir puertas metalicas / llaves / puertas."""
        player_pos, keys_held, rocks, filled_falls, diamonds, keys, doors, spikes, spikes_up = state
        metal_open = self._is_metal_open(rocks)

        h = len(diamonds) * 40.0
        h += len(doors) * 45.0
        h -= keys_held * 25.0
        h += len(spikes_up) * 20.0
        if self.metal_doors and not metal_open:
            h += 180.0
            if self.buttons and rocks:
                min_rb = min(
                    abs(rr - br) + abs(rc - bc)
                    for rr, rc in rocks
                    for br, bc in self.buttons
                )
                h += min_rb * 8.0
            h -= len(filled_falls) * 20.0
        if diamonds:
            pr, pc = player_pos
            h += min(abs(pr - dr) + abs(pc - dc) for dr, dc in diamonds)
        elif self.ladder_pos is not None:
            pr, pc = player_pos
            lr, lc = self.ladder_pos
            h += abs(pr - lr) + abs(pc - lc)
        return h

    def _safe_free_collect(self, state):
        """
        Paso de prioridad por fases: si desde la posicion actual se puede llegar
        a un diamante o llave cercano SIN mover rocas, SIN abrir puertas y SIN
        pisar spikes, toma el mas cercano como atajo (poda permutaciones inutiles).
        """
        player_pos, keys_held, rocks, filled_falls, diamonds, keys, doors, spikes, spikes_up = state
        if player_pos in spikes:
            return None
        open_metals = self._open_metal_doors(rocks)
        state_sets = (rocks, filled_falls, diamonds, keys, doors, spikes, spikes_up, open_metals, keys_held)
        parent = self._walk_bfs(player_pos, state_sets)

        best = None
        best_len = float("inf")
        for r, c in parent:
            for dr, dc, d_name in DIRECTIONS:
                npos = (r + dr, c + dc)
                if npos in rocks:
                    continue
                if npos in diamonds or (npos in keys and keys_held == 0):
                    dirs = self._reconstruct_dirs(parent, (r, c)) + [d_name]
                    if len(dirs) < best_len:
                        best_len = len(dirs)
                        if npos in diamonds:
                            ns = (
                                npos, keys_held, rocks, filled_falls,
                                diamonds - {npos}, keys, doors, spikes, spikes_up
                            )
                            best = (ns, "get_diamond", npos, dirs)
                        else:
                            ns = (
                                npos, 1, rocks, filled_falls,
                                diamonds, keys - {npos}, doors, spikes, spikes_up
                            )
                            best = (ns, "get_key", npos, dirs)
        return best

    def solve(self, max_expansions: int = 400000, max_time: float = 30.0) -> Optional[GameState]:
        if self.ladder_pos is None:
            print("No se encontro la escalera en el grid inicial")
            return None

        start = self.initial_state
        # Multi-cola por fases (comparten best_g para no repetir trabajo):
        # - pq_fast: prioriza diamantes cercanos, camino corto y menos spikes
        # - pq_phase: cuando hay metal-door, prioriza abrir puertas/llaves/boton primero
        use_phase_queue = bool(self.metal_doors and self.buttons)
        counter = 0
        pq_fast = [(self._heuristic(start), counter, 0, start, ())]
        pq_phase = [(self._heuristic_button(start), counter, 0, start, ())] if use_phase_queue else []
        best_g = {start: 0}
        expansions = 0
        t0 = time.time()

        def finish(history, action_item, total_keys):
            actions = [
                GameAction(a_type, coordinates=a_coords, path=a_dirs)
                for a_type, a_coords, a_dirs in (*history, action_item)
            ]
            print(f"Solucion encontrada en {expansions} expansiones ({time.time() - t0:.2f}s), {total_keys} teclas")
            return GameState(
                self.initial_grid,
                list(self.ladder_pos),
                len(actions),
                action_history=actions,
            )

        def push_state(ns, ng, new_history):
            nonlocal counter
            if ng < best_g.get(ns, float("inf")):
                best_g[ns] = ng
                counter += 1
                f_fast = ng * 0.15 + self._heuristic(ns)
                heapq.heappush(pq_fast, (f_fast, counter, ng, ns, new_history))
                if use_phase_queue:
                    f_phase = ng * 0.1 + self._heuristic_button(ns)
                    heapq.heappush(pq_phase, (f_phase, counter, ng, ns, new_history))

        # Cuando hay multiples puertas metalicas y no se encontro solucion completa
        # con los mapeos conocidos, guardamos el primer plan que presione un boton
        # aun no mapeado para hacer UN solo re-escaneo y descubrir que puerta abre.
        probe_plan = None
        multi_metal = len(self.metal_doors) > 1

        while (pq_fast or pq_phase) and expansions < max_expansions and (time.time() - t0) < max_time:
            # Alternar entre cola rapida y cola de fase (si hay metal-door)
            if use_phase_queue and pq_phase and (expansions % 2 == 1 or not pq_fast):
                _, _, g, state, history = heapq.heappop(pq_phase)
            else:
                _, _, g, state, history = heapq.heappop(pq_fast)

            if g > best_g.get(state, float("inf")):
                continue
            expansions += 1

            # Fase rapida: si hay un diamante/llave gratis al alcance sin tocar spikes
            # ni mover rocas ni abrir puertas, recogerlo siempre domina las demas ramas
            # (elimina permutaciones redundantes).
            free_step = self._safe_free_collect(state)
            if free_step is not None:
                ns, action_type, coords, dirs = free_step
                ng = g + len(dirs)
                push_state(ns, ng, (*history, (action_type, list(coords), dirs)))
                continue

            for ns, action_type, coords, dirs in self._expand(state):
                ng = g + len(dirs)
                action_item = (action_type, list(coords), dirs)

                if action_type == "go_ladder":
                    return finish(history, action_item, ng)

                # Registrar plan para descubrir que puerta abre un boton desconocido
                if (
                    multi_metal
                    and probe_plan is None
                    and action_type == "push_rock"
                    and tuple(coords) in self.buttons
                    and tuple(coords) not in self.button_door_map
                ):
                    probe_plan = (history, ("probe_button", list(coords), dirs), ng)

                push_state(ns, ng, (*history, action_item))

        if probe_plan is not None:
            history, action_item, total_keys = probe_plan
            actions = [
                GameAction(a_type, coordinates=a_coords, path=a_dirs)
                for a_type, a_coords, a_dirs in (*history, action_item)
            ]
            print(f"Plan parcial para probar boton {action_item[1]} ({total_keys} teclas, se re-escaneara al presionarlo)")
            return GameState(
                self.initial_grid,
                list(self.ladder_pos),
                len(actions),
                action_history=actions,
            )

        print(f"Sin solucion tras {expansions} expansiones ({time.time() - t0:.2f}s)")
        return None
