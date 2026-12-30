from diamond_rush_vision import DiamondRushVision
from smart_agent import SmartAgent
from keyboard_simulator import KeyboardSimulator
from game_state import GameState
import argparse
import asyncio

# TODO recortar assets en resolucion de portatil 1366x768

def parse_args():
    parser = argparse.ArgumentParser(description="Diamond Rush Bot")
    parser.add_argument(
        "--show-image",
        action="store_true",
        help="Muestra la ventana de debug con las celdas detectadas antes de ejecutar.",
    )
    return parser.parse_args()

def _find_metal_doors(grid):
    doors = set()
    for r, row in enumerate(grid):
        for c, cell in enumerate(row):
            if cell is not None and cell.cell_type == "metal-door":
                doors.add((r, c))
    return doors

def main():
    args = parse_args()
    button_door_map = {}
    while True:
        vision = DiamondRushVision()

        # first_grid = vision.debug_mode("screenshots/screenshot18.png")
        
        first_grid = vision.realtime_mode(show_image=args.show_image)
        # Simular desde la primera grilla hasta el final
        agent = SmartAgent(first_grid)
        # Debug
        print("Grid inicial capturado, iniciando simulacion del agente...")
        print(first_grid)
        if agent.game_state is None:
            continue
        else:
            winner_state : GameState = agent.simulate(button_door_map=button_door_map)
            if winner_state is None:
                print("No se encontro solucion para esta captura.")
                continue

            is_probe = bool(
                winner_state.action_history
                and winner_state.action_history[-1].action == "probe_button"
            )
            probed_button = (
                tuple(winner_state.action_history[-1].coordinates) if is_probe else None
            )
            doors_before = _find_metal_doors(first_grid) if is_probe else set()

            key_simulator = KeyboardSimulator(winner_state)
            asyncio.run(key_simulator.execute_actions())

            # Si se presiono un boton con multiples puertas metalicas, hacemos UN
            # unico re-escaneo para registrar que puerta abrio ese boton.
            if is_probe and probed_button is not None:
                after_grid = vision.realtime_mode(show_image=args.show_image)
                if after_grid is not None:
                    doors_after = _find_metal_doors(after_grid)
                    opened = doors_before - doors_after
                    if opened:
                        button_door_map[probed_button] = opened
                        print(f"Boton {probed_button} abrio puerta(s): {opened}")
            else:
                button_door_map = {}
        


if __name__ == "__main__":
    main()
