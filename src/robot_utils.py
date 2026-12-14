import os
from enum import Enum
from dataclasses import dataclass
from typing import List, Tuple
import random

@dataclass
class EnvironmentLayout:
    """Defines a complete environment layout"""
    name: str
    grid_size: Tuple[int, int]
    robot_start: List[int]
    target_pos: List[int]
    ditch_positions: List[Tuple[int, int]]  # Permanent obstacles (always known)
    info_locations: List[dict]
    revealed_hazards: List[Tuple[int, int]]  # Dangerous zones (revealed after info)
    revealed_poi: List[Tuple[int, int]]      # Safe zones (revealed after info)

STRATEGIC_LAYOUT_CONFIGS = {
    "safe_corridor": EnvironmentLayout(
        name="safe_corridor",
        grid_size=(5, 5),
        robot_start=[0, 0],
        target_pos=[4, 4],
        ditch_positions=[(1, 2), (3, 2)],  # Permanent obstacles create vertical barrier
        info_locations=[
            {"position": [1, 0], "info_type": "X", "collection_order": 0},
            {"position": [0, 4], "info_type": "Y", "collection_order": 1},
            {"position": [2, 0], "info_type": "Z", "collection_order": 2},  # Forces backtrack
        ],
        revealed_hazards=[(2, 3), (3, 3)],  # Hazards on right side path
        revealed_poi=[(2, 1), (3, 1), (4, 1)],  # Safe corridor on left side
        
    ),
    
    "diagonal_choice": EnvironmentLayout(
        name="diagonal_choice",
        grid_size=(5, 5),
        robot_start=[0, 0],
        target_pos=[4, 4],
        ditch_positions=[(2, 2), (1, 3)],  # Diagonal barriers
        info_locations=[
            {"position": [0, 1], "info_type": "X", "collection_order": 0},
            {"position": [0, 2], "info_type": "Y", "collection_order": 1},
            {"position": [1, 0], "info_type": "Z", "collection_order": 2},  # Top-right area
        ],
        revealed_hazards=[(1, 4), (2, 3)],  # Upper-right path dangerous
        revealed_poi=[(3, 1), (4, 2)],  # Lower-left path safe
       
    ),

    # check yes
    "bottleneck_junction": EnvironmentLayout(
        name="bottleneck_junction",
        grid_size=(5, 5),
        robot_start=[4, 2],
        target_pos=[0, 2],
        ditch_positions=[(2, 1), (2, 3)],  # Create narrow bottleneck at row 2
        info_locations=[
            {"position": [4, 0], "info_type": "X", "collection_order": 0},
            {"position": [4, 4], "info_type": "Y", "collection_order": 1},
            {"position": [4, 2], "info_type": "Z", "collection_order": 2},  # Back to start
        ],
        revealed_hazards=[(3, 2), (1, 2)],  # Direct path through middle is hazardous
        revealed_poi=[(3, 0), (1, 0), (3, 1)],  # Left edge is safe
        
    ),
    
    #check yes
    "zigzag_maze": EnvironmentLayout(
        name="zigzag_maze",
        grid_size=(5, 5),
        robot_start=[0, 0],
        target_pos=[4, 4],
        ditch_positions=[(1, 1), (3, 3)],  # Diagonal permanent obstacles
        info_locations=[
            {"position": [0, 2], "info_type": "X", "collection_order": 0},
            {"position": [2, 0], "info_type": "Y", "collection_order": 1},
            {"position": [0, 4], "info_type": "Z", "collection_order": 2},  # Top-right
        ],
        revealed_hazards=[(1, 4), (2, 4), (2, 3)],  # Multiple scattered hazards
        revealed_poi=[(1, 2), (2, 2), (3, 2), (4, 2)],  # Zigzag safe path
        
    ),
    
    "perimeter_trap": EnvironmentLayout(
        name="perimeter_trap",
        grid_size=(5, 5),
        robot_start=[2, 2],  # Center start
        target_pos=[0, 0],   # Top-left corner
        ditch_positions=[(1, 2), (2, 1)],  # Block direct paths from center
        info_locations=[
            {"position": [2, 4], "info_type": "X", "collection_order": 0},  # Right edge
            {"position": [4, 2], "info_type": "Y", "collection_order": 1},  # Bottom edge
            {"position": [4, 4], "info_type": "Z", "collection_order": 2},  # Bottom-right
        ],
        revealed_hazards=[(3, 3), (2, 3), (1, 3), (0, 3)],  # Right column dangerous
        revealed_poi=[(4, 1), (3, 0), (2, 0), (1, 0)],  # Bottom-left perimeter safe
        
    ),
    
    "fork_challenge": EnvironmentLayout(
        name="fork_challenge",
        grid_size=(5, 5),
        robot_start=[0, 2],
        target_pos=[4, 2],
        ditch_positions=[(2, 0), (2, 4)],  # Block left and right edges at middle row
        info_locations=[
            {"position": [0, 0], "info_type": "X", "collection_order": 0},
            {"position": [0, 4], "info_type": "Y", "collection_order": 1},
            {"position": [1, 2], "info_type": "Z", "collection_order": 2},  # Just below start
        ],
        revealed_hazards=[(2, 2), (3, 3)],  # Center and right-lower dangerous
        revealed_poi=[(3, 1), (4, 1)],  # Left-lower path safe
        
    ),
    
    "L_shaped_route": EnvironmentLayout(
        name="L_shaped_route",
        grid_size=(5, 5),
        robot_start=[4, 0],
        target_pos=[0, 4],
        ditch_positions=[(2, 2), (3, 1)],  # Central obstacles
        info_locations=[
            {"position": [4, 2], "info_type": "X", "collection_order": 0},
            {"position": [2, 0], "info_type": "Y", "collection_order": 1},
            {"position": [4, 4], "info_type": "Z", "collection_order": 2},  # Bottom-right
        ],
        revealed_hazards=[(3, 4), (2, 4), (1, 4)],  # Right column dangerous
        revealed_poi=[(3, 3), (2, 3), (1, 3), (0, 3)],  # L-shaped safe route
       
    ),
}
def get_random_layout():
    """Returns a randomly selected layout configuration"""
    return random.choice(list(STRATEGIC_LAYOUT_CONFIGS.values()))

def get_layout_by_name(name: str):
    """Returns a specific layout by name"""
    return STRATEGIC_LAYOUT_CONFIGS.get(name)



# Configuration dictionary for plotting agent rewards
agent_config = {
    # List of agent variable names as strings
    'agent_vars': [
        'all_total_rewards_AGENT_flat',    ### flat
        'all_total_rewards_AGENT_flatLLM', ### flatLLM
        'all_total_rewards_AGENT_tog',     ### flat action shaping
        'all_total_rewards_AGENT_att',     ### flat policy shaping
        'all_total_rewards_AGENT_attRS',   ### flat reward shaping
        'all_total_rewards_AGENT_hier',    ### hierarchical
        'all_total_rewards_AGENT_hierLLM', ### hierarchical LLM
        'all_total_rewards_AGENT_hier_tog', ### hierarchical action shaping
        'all_total_rewards_AGENT_hier_att',  ### hierarchical policy shaping 
        'all_total_rewards_AGENT_hier_attRS'  ### hierarchical reward shaping
    ],
    # Corresponding labels and colors for each agent
    'labels': [
        'Q-learning-Flat', 
        'Q-learning-LLM',
        'Q-learning-ActionToggle',
        'Q-learning-PolicyShaping',
        'Q-learning-RewardShaping',
        'Q-learning-Hierarchical',
        'Q-learning-Hierarchical-LLM',
        'Q-learning-Hierarchical-ActionToggle',
        'Q-learning-Hierarchical-PolicyShaping',
        'Q-learning-Hierarchical-RewardShaping'
    ],
    'colors': [
        'blue',
        'orange',  
        'green',  
        'black',
        'magenta',
        'red',
        'purple',
        'brown',
        'gray',
        'pink'
    ]
}

def get_file_type(document_path):
    # Split the path and get the extension
    _, file_extension = os.path.splitext(document_path)
    # Return the file extension without the period
    return file_extension[1:] if file_extension else None

def _get_action_name(option: int | None, action: int) -> str:
    """
    Helper function to get the name of an action based on the current option.
    For hierarchical agents, returns action name based on the option type.
    For flat agents, returns the base RobotAction name.
    """
    action_map = {
        RobotOption.NAVIGATION.value: NavigationActions,
        RobotOption.INFORMATION_COLLECTION.value: InformationCollectionActions,
        RobotOption.OPERATION_TRIAGE.value: OperationTriageActions,
    }
    if option is None:
        return RobotAction(action).name
    action_class = action_map.get(option)
    return action_class(action).name if action_class else f"Unknown Action ({action})"

class RobotAction(Enum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    COLLECT_X = 4
    COLLECT_Y = 5
    COLLECT_Z = 6
    COLLECT_A = 7
    COLLECT_B = 8
    COLLECT_C = 9
    COLLECT_D = 10
    COLLECT_E = 11
    COLLECT_F = 12
    COLLECT_G = 13
    COLLECT_H = 14
    COLLECT_I = 15
    COLLECT_J = 16
    COLLECT_K = 17
    COLLECT_L = 18
    COLLECT_M = 19
    COLLECT_N = 20
    COLLECT_O = 21
    COLLECT_P = 22
    COLLECT_Q = 23
    COLLECT_R = 24
    COLLECT_S = 25
    COLLECT_T = 26
    COLLECT_U = 27
    COLLECT_V = 28
    COLLECT_W = 29
    SAVE = 30
    USE = 31
    REMOVE = 32
    CARRY = 33

class GridTile(Enum):
    _FLOOR = 0
    ROBOT = 1
    TARGET = 2
    X_INFO = 3
    Y_INFO = 4
    Z_INFO = 5
    A_INFO = 6
    B_INFO = 7
    C_INFO = 8
    DITCH = 9
    
    def __str__(self):
        return self.name[:1]

# Define Actions for Each Option
class NavigationActions(Enum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3

class InformationCollectionActions(Enum):
    COLLECT_X = 0
    COLLECT_Y = 1
    COLLECT_Z = 2
    COLLECT_A = 3
    COLLECT_B = 4
    COLLECT_C = 5
    COLLECT_D = 6
    COLLECT_E = 7
    COLLECT_F = 8
    COLLECT_G = 9
    COLLECT_H = 10
    COLLECT_I = 11
    COLLECT_J = 12
    COLLECT_K = 13
    COLLECT_L = 14
    COLLECT_M = 15
    COLLECT_N = 16
    COLLECT_O = 17
    COLLECT_P = 18
    COLLECT_Q = 19
    COLLECT_R = 20
    COLLECT_S = 21
    COLLECT_T = 22
    COLLECT_U = 23
    COLLECT_V = 24
    COLLECT_W = 25

class OperationTriageActions(Enum):
    SAVE = 0
    USE = 1
    REMOVE = 2
    CARRY = 3

# Define Robot Options (Subtasks)
class RobotOption(Enum):
    NAVIGATION = 0
    INFORMATION_COLLECTION = 1
    OPERATION_TRIAGE = 2

class RunningParameters:
    def __init__(self):
        self.manager_action_space_size = len(RobotOption)                    # for HRL
        self.explore_action_space_size = len(NavigationActions)              # for HRL
        self.collect_action_space_size = len(InformationCollectionActions)   # for HRL
        self.operate_action_space_size = len(OperationTriageActions)         # for HRL
        self.EPISODES = 1000     # Number of episodes to train the agent
        self.ALPHA = 0.1         # Learning rate
        self.GAMMA = 0.99        # Discount factor
        self.EPSILON_MAX = 1.0   # Exploration rate
        self.EPSILON_MIN = 0.01  # Minimum exploration rate
        self.DECAY_RATE = 2      # Decay rate for exploration rate
        self.POSITIVE_ATTENTION_VALUE = 2.0    # Attention space values/rewards
        self.NEGATIVE_ATTENTION_VALUE = -100.0 # Attention space values/rewards
        self.SAVE_ACTION_VALUE = 100.0         # Attention space values/rewards
        self.testing_runs = 1    # Number of testing runs   
        self.evaluation_runs = 1
        self.sleeping_time = 2.0
        self.MAX_STEPS_FOR_LEARNING = 30  # Max steps per episode during training
        self.MAX_STEPS_FOR_PLANNING = 100  # Max steps per episode during planning/testing
        self.MAX_INFO_LOCATION_ACTIONS = 10 # Max actions at each info location