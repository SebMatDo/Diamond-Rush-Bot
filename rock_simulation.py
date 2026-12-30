
import copy
from game_action import GameAction
from a_star import AStar
from collections import deque

DIRECTION_MAP = {
    (-1, 0): "up",
    (1, 0): "down",
    (0, -1): "left",
    (0, 1): "right",
}
BUTTON_TYPES = ("push-button", "push_button", "button")


class RockSimulation:
    def __init__(self, grid, player_pos, rock_pos, target_pos):
        self.grid = copy.deepcopy(grid)  # Esta grilla estara actualizada al finalizar la simulacion
        self.player_pos = tuple(player_pos)
        self.path = []                # Path completo seguido por el jugador
        self.directions = []          # Direcciones seguidas por el jugador
        self.rock_start = tuple(rock_pos)
        self.target_pos = tuple(target_pos)
        self.action_history = []  # Acciones tomadas durante la simulacion
        self.action = "push_rock"
        self.rock_final = None

    def is_in_bounds(self, pos, grid=None):
        g = self.grid if grid is None else grid
        r, c = pos
        return 0 <= r < len(g) and 0 <= c < len(g[0])

    def is_walkable(self, pos, grid=None):
        g = self.grid if grid is None else grid
        if not self.is_in_bounds(pos, g):
            return False
        r, c = pos
        cell = g[r][c]
        return cell is not None and cell.walkable

    def is_empty(self, pos, grid=None):
        g = self.grid if grid is None else grid
        if not self.is_in_bounds(pos, g):
            return False
        r, c = pos
        cell = g[r][c]
        return cell is not None and cell.cell_type in ("terrain", "fall", *BUTTON_TYPES)

    def _move_rock_on_grid(self, grid, old_rock_pos, new_rock_pos):
        # Actualizamos la celda anterior de la roca volviendola terreno
        old_r, old_c = old_rock_pos
        old_cell = grid[old_r][old_c]
        if old_cell is not None and old_cell.cell_type == "rock":
            old_cell.cell_type = "terrain"
            old_cell.weight = 1
            old_cell.walkable = True

        # Actualizamos la nueva celda de la roca segun su tipo
        new_r, new_c = new_rock_pos
        new_cell = grid[new_r][new_c]
        if new_cell is None:
            return
        if new_cell.cell_type == "fall":
            new_cell.cell_type = "rock-in-fall"
            new_cell.weight = 1
            new_cell.walkable = True
        elif new_cell.cell_type in BUTTON_TYPES:
            new_cell.cell_type = "rock-in-button"
            new_cell.weight = 200
            # Activar un boton abre las puertas metalicas en esta rama
            for row in grid:
                for cell in row:
                    if cell is not None and cell.cell_type == "metal-door":
                        cell.cell_type = "terrain"
                        cell.weight = 1
                        cell.walkable = True
        elif new_cell.cell_type == "terrain":
            new_cell.cell_type = "rock"
            new_cell.weight = 10000

    def update_grid(self, rock_pos):
        self._move_rock_on_grid(self.grid, self.rock_start, rock_pos)

    def simulate(self):
        visited = set()
        queue = deque()

        # Cada rama lleva su propia grilla, ruta y direcciones:
        # (rock_pos, player_pos, path, directions, grid)
        initial_grid = copy.deepcopy(self.grid)
        queue.append((self.rock_start, self.player_pos, [], [], initial_grid))

        while queue:
            rock_pos, player_pos, path, directions, branch_grid = queue.popleft()

            if rock_pos == self.target_pos:
                self.grid = branch_grid
                self.player_pos = player_pos
                self.path = path
                self.directions = directions
                self.rock_final = rock_pos
                self.action_history.append(
                    GameAction("push_rock", coordinates=list(rock_pos), path=directions)
                )
                return True

            for (dx, dy), push_dir in DIRECTION_MAP.items():
                push_from = (rock_pos[0] - dx, rock_pos[1] - dy)
                new_rock_pos = (rock_pos[0] + dx, rock_pos[1] + dy)

                state_key = (rock_pos, push_from, player_pos)
                if state_key in visited:
                    continue
                visited.add(state_key)

                if not self.is_in_bounds(new_rock_pos, branch_grid):
                    continue

                if not (self.is_walkable(push_from, branch_grid) and self.is_empty(new_rock_pos, branch_grid)):
                    continue

                # Encontramos el camino del jugador hasta push_from en la grilla de esta rama
                astar = AStar(start=player_pos, goal=push_from, grid=branch_grid)
                astar.search()
                if astar.total_weight == float('inf') or not astar.path:
                    continue

                # Respetamos los pesos altos: no permitir cruzar rocas ni obstaculos.
                # Se permite pararse en un "spike" en push_from (pasa a "spike-up" al empujar).
                effective_weight = astar.total_weight
                push_from_cell = branch_grid[push_from[0]][push_from[1]]
                if len(astar.path) > 1 and push_from_cell is not None and push_from_cell.cell_type == "spike":
                    effective_weight -= push_from_cell.weight
                if effective_weight >= 10000:
                    continue

                # Construimos el camino y las direcciones propios de esta rama,
                # incluyendo el paso final de empuje (push_dir).
                step_path = astar.path if not path else astar.path[1:]
                new_path = path + step_path + [rock_pos]
                new_directions = directions + astar.directions + [push_dir]

                # Clonamos la grilla de esta rama para no contaminar otras ramas
                next_grid = copy.deepcopy(branch_grid)
                self._move_rock_on_grid(next_grid, rock_pos, new_rock_pos)

                # Si push_from es un spike, se activa solo en esta rama
                next_push_cell = next_grid[push_from[0]][push_from[1]]
                if next_push_cell is not None and next_push_cell.cell_type == "spike":
                    next_push_cell.cell_type = "spike-up"
                    next_push_cell.weight = 100000

                # Ahora el jugador queda donde estaba la roca
                queue.append((new_rock_pos, rock_pos, new_path, new_directions, next_grid))

        return False