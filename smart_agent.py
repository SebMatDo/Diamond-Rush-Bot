

from typing import List
from cell import Cell
from rock_simulation import RockSimulation
from game_state import GameState
from game_action import GameAction
from state_solver import StateSolver
from collections import deque

class SmartAgent:
    # El agente define la estrategia a seguir para resolver el juego
    def __init__(self, first_grid : List[List[Cell | None]]):
        player_pos = None
        for row in range(0,len(first_grid)):
            for col in range(0,len(first_grid[row])):
                if first_grid[row][col] != None and first_grid[row][col].cell_type=="player":
                    player_pos = [row, col]
        if player_pos is None:
            game_state = None
            self.game_state = None
        else:
            game_state = GameState(first_grid, player_pos, 0, [])
            self.game_state = game_state
        

    def _state_signature(self, state: GameState):
        # Firma compacta para podar estados ya explorados (evita loops y explosion combinatoria)
        grid_sig = tuple(
            tuple(cell.cell_type if cell is not None else None for cell in row)
            for row in state.grid
        )
        return (tuple(state.player_pos), state.player_has_key, grid_sig)

    def _replace_with_terrain(self, grid, coords):
        r, c = coords
        new_terrain = Cell(coordinates=coords, cell_type="terrain")
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < len(grid) and 0 <= nc < len(grid[0]):
                neighbors.append(grid[nr][nc])
        new_terrain.set_neighbors(neighbors)
        grid[r][c] = new_terrain

    def simulate(self, max_steps: int = 2000, button_door_map: dict | None = None):
        # Usa el solver compacto A* (state_solver.py) con macro-pasos y estados
        # inmutables hashables. No poda rocas en esquinas.
        if self.game_state is None:
            print("No se pudo encontrar la posicion del jugador en el grid inicial")
            return None
        solver = StateSolver(
            self.game_state.grid,
            self.game_state.player_pos,
            button_door_map=button_door_map,
        )
        return solver.solve()

    def simulate_legacy_dfs(self, max_steps: int = 2000):
        # Esta funcion se encarga de simular el juego con un loop
        # Se devuelve el estado del juego al lograr la meta
        # En cada paso se guarda la accion tomaada por cada estado de juego
        # Se tiene una pila de acciones en orden para ir de forma greedy a la solucion pero si no se puede hacer la accion
        # se hace la siguiente y asi, si no hay ninguna accion se considera unn camino bloqueado y se devuelve hasta el ultimo estado viable
        # Retorna el game state donde se gana junto con sus acciones
        if self.game_state is None:
            print("No se pudo encontrar la posicion del jugador en el grid inicial")
            return None
        state_stack : deque = deque()
        visited_states = set()
        simulated_game_state : GameState = self.game_state
        visited_states.add(self._state_signature(simulated_game_state))
        simulated_action : GameAction = simulated_game_state.get_next_action()
        steps = 0
        while steps < max_steps:
            steps += 1
            match simulated_action.action:
                case "get_diamond":
                    next_state : GameState = simulated_game_state.clone()
                    next_state.game_state += 1
                    self._replace_with_terrain(next_state.grid, simulated_action.coordinates)

                    pr, pc = simulated_game_state.player_pos
                    if next_state.grid[pr][pc] is not None and next_state.grid[pr][pc].cell_type == "player":
                        self._replace_with_terrain(next_state.grid, simulated_game_state.player_pos)

                    next_state.player_pos = simulated_action.coordinates
                    next_state.action_history.append(simulated_action)
                    next_state.check_objects_in_grid()

                    sig = self._state_signature(next_state)
                    if sig not in visited_states:
                        visited_states.add(sig)
                        state_stack.append(simulated_game_state)
                        simulated_game_state = next_state
                        print("Llego a nuevo estado get diamond")
                case "get_key":
                    next_state : GameState = simulated_game_state.clone()
                    next_state.game_state += 1
                    next_state.player_has_key = True
                    self._replace_with_terrain(next_state.grid, simulated_action.coordinates)

                    pr, pc = simulated_game_state.player_pos
                    if next_state.grid[pr][pc] is not None and next_state.grid[pr][pc].cell_type == "player":
                        self._replace_with_terrain(next_state.grid, simulated_game_state.player_pos)

                    next_state.player_pos = simulated_action.coordinates
                    next_state.action_history.append(simulated_action)
                    next_state.check_objects_in_grid()

                    sig = self._state_signature(next_state)
                    if sig not in visited_states:
                        visited_states.add(sig)
                        state_stack.append(simulated_game_state)
                        simulated_game_state = next_state
                        print("Llego a nuevo estado get key")
                case "open_door":
                    next_state : GameState = simulated_game_state.clone()
                    next_state.game_state += 1
                    next_state.player_has_key = False
                    self._replace_with_terrain(next_state.grid, simulated_action.coordinates)

                    pr, pc = simulated_game_state.player_pos
                    if next_state.grid[pr][pc] is not None and next_state.grid[pr][pc].cell_type == "player":
                        self._replace_with_terrain(next_state.grid, simulated_game_state.player_pos)

                    next_state.player_pos = simulated_action.coordinates
                    next_state.action_history.append(simulated_action)
                    next_state.check_objects_in_grid()

                    sig = self._state_signature(next_state)
                    if sig not in visited_states:
                        visited_states.add(sig)
                        state_stack.append(simulated_game_state)
                        simulated_game_state = next_state
                        print("Llego a nuevo estado open door")
                case "push_rock" | "push_rock_terrain":
                    rock_simulation : RockSimulation = simulated_action
                    next_state : GameState = simulated_game_state.clone()
                    next_state.game_state += 1
                    next_state.grid = rock_simulation.grid

                    pr, pc = simulated_game_state.player_pos
                    if next_state.grid[pr][pc] is not None and next_state.grid[pr][pc].cell_type == "player":
                        self._replace_with_terrain(next_state.grid, simulated_game_state.player_pos)

                    next_state.player_pos = rock_simulation.player_pos
                    next_state.check_objects_in_grid()
                    for ac in rock_simulation.action_history:
                        next_state.action_history.append(ac)

                    sig = self._state_signature(next_state)
                    if sig not in visited_states:
                        visited_states.add(sig)
                        state_stack.append(simulated_game_state)
                        simulated_game_state = next_state
                        print("Llego a nuevo estado rock push")
                case "go_spike":
                    next_state: GameState = simulated_game_state.clone()
                    next_state.game_state += 1

                    r, c = simulated_action.coordinates
                    cell = next_state.grid[r][c]
                    if cell and cell.cell_type == "spike":
                        cell.cell_type = "spike-up"
                        cell.weight = 100000

                    next_state.player_pos = simulated_action.coordinates
                    next_state.action_history.append(simulated_action)
                    next_state.check_objects_in_grid()

                    sig = self._state_signature(next_state)
                    if sig not in visited_states:
                        visited_states.add(sig)
                        state_stack.append(simulated_game_state)
                        simulated_game_state = next_state
                        print("Llego a nuevo estado go spike")
                case "go_ladder":
                    next_state : GameState = simulated_game_state.clone()
                    next_state.game_state += 1
                    simulated_game_state = next_state
                    simulated_game_state.action_history.append(simulated_action)
                    print("Se encontró simulacion hasta go ladder")
                    return simulated_game_state
                case "None":
                    if len(state_stack) > 0:
                        simulated_game_state = state_stack.pop()
                        print("Me devolvi un estado")
                    else:
                        print("No hay mas game state, no encontre la solucion")
                        return simulated_game_state
            simulated_action : GameAction | RockSimulation = simulated_game_state.get_next_action()
        print("Limite de pasos alcanzado sin solucion")
        return simulated_game_state