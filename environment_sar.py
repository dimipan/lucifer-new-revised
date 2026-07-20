import os
import gymnasium as gym
import random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from gymnasium import spaces
from typing import Optional, Literal
from InformationCollection import InfoLocation, InfoCollectionSystem
from robot_utils import get_file_type, RobotAction, RobotOption, NavigationActions, InformationCollectionActions, OperationTriageActions
from shaping_mechanisms import RewardShapingMechanism


# =====================================================================
# PATH-1 REVISION: per-episode hazard-config pool + simulated grounding
# =====================================================================
from dataclasses import dataclass, field
from typing import List, Tuple

@dataclass
class HazardConfig:
    config_id: str
    hazards: List[Tuple[int, int]]      # ground-truth fires (invisible)
    poi: List[Tuple[int, int]]          # safe zones
    reports: List[str]                  # standard-report paraphrases

# Pool for the DEFAULT 5x5 map (start (2,1), target (0,3),
# ditches (1,0),(2,0),(1,2), info locs (1,1),(3,0),(3,2)).
# Target entries are (0,2),(0,4),(1,3): the hazard UNION covers all three
# (config-blind agents get a structural collision floor), while each single
# config leaves at least one entry open (masked clients always have a path).
DEFAULT_HAZARD_CONFIG_POOL = [
    HazardConfig("A", [(0, 2), (1, 3)], [(1, 4)], [
        "There is a fire at the bank and another fire at the school. A safe area is the garage.",
        "Fire reported at the bank. The school is also burning. The garage is safe.",
        "We have flames at the bank and the school, but the garage is a safe zone.",
    ]),
    HazardConfig("B", [(0, 4), (1, 3)], [(0, 1)], [
        "A fire was reported at the train station and there is a fire at the pharmacy. A safe area is the mall.",
        "The train station is on fire, the pharmacy too. Head for the mall, it is safe.",
        "Flames at the train station and the pharmacy. The mall remains a safe zone.",
    ]),
    HazardConfig("C", [(0, 2), (0, 4)], [(2, 3)], [
        "There is a fire at the hospital and the bakery. A safe area is the depot.",
        "Hospital and bakery are burning. The depot is safe.",
        "Fires reported at the hospital and the bakery. The depot is a safe zone.",
    ]),
]

class SimulatedGroundingCache:
    """Stand-in for the Context Extractor at a fixed accuracy (0.995 default).
    Memoised PER UNIQUE REPORT STRING: first sighting = one 'LLM call',
    replay afterwards. Grounding ERRORS PROPAGATE: on a miss, the WRONG
    config's hazards/poi are revealed, while collisions are still judged
    against ground truth -- grounding and control faults stay separable."""
    def __init__(self, pool, accuracy=0.995, seed=None):
        self.by_id = {c.config_id: c for c in pool}
        self.report_to_id = {r: c.config_id for c in pool for r in c.reports}
        self.accuracy = accuracy
        self.rng = np.random.default_rng(seed)
        self.cache = {}
        self.llm_calls = 0
        self.cache_hits = 0

    def ground(self, report_text):
        true_id = self.report_to_id[report_text]
        if report_text in self.cache:
            self.cache_hits += 1
        else:
            self.llm_calls += 1
            if self.rng.random() < self.accuracy:
                self.cache[report_text] = true_id
            else:
                others = [i for i in self.by_id if i != true_id]
                self.cache[report_text] = str(self.rng.choice(others))
        gid = self.cache[report_text]
        return self.by_id[gid], gid == true_id

class RealGroundingCache:
    """Real Context Extractor wrapper with the SAME interface and caching
    policy as SimulatedGroundingCache. Pipeline per unique report string:
      1. LLM classification (names -> HAZ/POI)   [probabilistic, cached]
      2. semantic-map lookup (name -> cell)      [deterministic, auditable]
      3. grounded coordinate lists               [compared to ground truth]
    First sighting of a paraphrase = one LLM call; recurrences replay the
    cache. With K configs x P paraphrases the whole run costs K*P calls; the
    cache can be persisted (cache_path) to pay them once per study.
    Requires ollama; see LLM_ContextExtractor.DisasterResponseAssistant."""

    def __init__(self, pool, data_path="sar_data_study.json", cache_path=None,
                 model_name="gemma2"):
        import json as _json
        self.by_truth = {c.config_id: c for c in pool}
        self.report_to_id = {r: c.config_id for c in pool for r in c.reports}
        kb = _json.load(open(data_path))
        self.semantic_map = {k.lower(): tuple(v) for k, v in
                             kb["locations_in_the_map_and_the_corresponding_coordinates"].items()}
        # Assistant is built LAZILY on the first cache MISS: a fully warm
        # cache (e.g. from preflight_grounding.py) means training never
        # touches ollama at all.
        self._data_path, self._model_name = data_path, model_name
        self.assistant = None
        self.cache_path = cache_path
        self.cache = {}
        if cache_path and os.path.exists(cache_path):
            self.cache = _json.load(open(cache_path))
        self.llm_calls = 0
        self.cache_hits = 0

    def ground(self, report_text):
        import json as _json
        if report_text in self.cache:
            self.cache_hits += 1
            hazards, poi = self.cache[report_text]
        else:
            self.llm_calls += 1
            if self.assistant is None:
                from llm import DisasterResponseAssistant   # needs ollama
                self.assistant = DisasterResponseAssistant(self._data_path, "json",
                                                           model_name=self._model_name)
            parsed = self.assistant.generate_response(report_text)   # names+categories
            hazards, poi = [], []
            for loc in parsed.get("locs", []):
                cell = self.semantic_map.get(str(loc.get("location", "")).lower())
                if cell is None:
                    continue                          # unmapped name: logged by omission
                (hazards if loc.get("category") == "HAZ" else poi).append(list(cell))
            self.cache[report_text] = [hazards, poi]
            if self.cache_path:
                _json.dump(self.cache, open(self.cache_path, "w"))
        true_cfg = self.by_truth[self.report_to_id[report_text]]
        correct = (set(map(tuple, hazards)) == set(map(tuple, true_cfg.hazards))
                   and set(map(tuple, poi)) == set(map(tuple, true_cfg.poi)))
        grounded = HazardConfig("LLM", [tuple(h) for h in hazards],
                                [tuple(p) for p in poi], [report_text])
        return grounded, correct


# =====================================================================

class searchANDrescueRobot:
    def __init__(self, grid_rows: int, grid_cols: int, info_number_needed: int, attention: bool, hierarchical: bool, layout_config=None,
                max_info_location_actions: int = 1, hazard_config_pool=None, use_real_llm: bool = False,
                grounding_accuracy: float = 0.995, config_seed=None):
        # PATH-1: per-episode hazard-config pool (None -> original behaviour)
        self.hazard_config_pool = hazard_config_pool
        self.config_rng = np.random.default_rng(config_seed)
        if hazard_config_pool and use_real_llm:
            self.grounding = RealGroundingCache(hazard_config_pool,
                                                cache_path="grounding_cache.json")
        elif hazard_config_pool:
            self.grounding = SimulatedGroundingCache(hazard_config_pool, grounding_accuracy, config_seed)
        else:
            self.grounding = None
        self.use_real_llm = use_real_llm
        self.active_config = None
        self.active_report = None
        self.grounded_config_id = None
        self.grounding_correct = None
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.hierarchical = hierarchical
        self.attention = attention
        self.info_number_needed = info_number_needed
        self.layout_config = layout_config
        self.max_info_location_actions = max_info_location_actions
        self._reset()

        # Define information locations
        if layout_config is not None:
            # Use layout config info locations
            info_locations = [
                InfoLocation(
                    position=loc["position"],
                    info_type=loc["info_type"],
                    collection_order=loc["collection_order"]
                )
                for loc in layout_config.info_locations
            ]
        else:
            # Use default dynamic generation
            info_locations = self._generate_info_locations(info_number_needed)
        
        print(info_locations)
        self.info_system = InfoCollectionSystem(info_locations)
        
        # Initialize other attributes
        self.ask_action_counter = 0
        self.visited_information_state = False
        self.input_received = False
        self.GENERAL_FIRES_UNKNOWN_TO_THE_AGENT = [(1, 3), (2, 3), (3, 1)] ## for evaluation
        self.POIs, self.fires, self.hazards, self.poi = [], [], [], []
        self.sensor_readings = {}
        self.visited_pois = set()
        
        # Action tracking at info locations
        self.info_location_actions = {tuple(loc.position): 0 for loc in info_locations}

        # Load the disaster response assistant only when real LLM calls are
        # requested (lazy import keeps the pipeline runnable without ollama)
        self.assistant = None
        if self.use_real_llm and self.hazard_config_pool is None:
            # Legacy (no-pool) path only: pool-mode real grounding goes
            # through RealGroundingCache, which imports lazily on cache miss.
            from LLM_ContextExtractor import DisasterResponseAssistant
            document_path = "sar_data.json"
            document_type = get_file_type(document_path)
            self.assistant = DisasterResponseAssistant(document_path, document_type)

        # Add collision counter
        self.hazard_collisions = 0
        self.episode_collisions = 0  # Track collisions per episode
    

    def _generate_info_locations(self, count):
        """
        Generate information locations dynamically based on the requested count.
        
        Args:
            count (int): Number of information locations to generate
            
        Returns:
            list: List of InfoLocation objects
        """
        # Default locations for up to 6 info points
        all_possible_locations = [
            InfoLocation([1, 1], "X", 0),
            InfoLocation([3, 0], "Y", 1),
            InfoLocation([3, 2], "Z", 2),
            InfoLocation([1, 3], "A", 3),
            InfoLocation([3, 3], "B", 4),
            InfoLocation([2, 2], "C", 5)
        ]
        
        # Return only the requested number of locations
        return all_possible_locations[:count]
    

    def _reset(self, seed=None):
        self.ask_action_counter = 0

        # Use layout config if available
        if self.layout_config is not None:
            # Use layout config positions
            self.init_positions = [self.layout_config.robot_start]
            self.robot_pos = self.layout_config.robot_start.copy()
            self.target_pos = self.layout_config.target_pos.copy()
            self.ditches = self.layout_config.ditch_positions.copy()
            
            # SET HAZARDS AND POIs FROM LAYOUT CONFIG (THIS IS KEY!)
            self.GENERAL_FIRES_UNKNOWN_TO_THE_AGENT = self.layout_config.revealed_hazards.copy()
            # Store POI separately for later revelation
            self._layout_poi = self.layout_config.revealed_poi.copy()
        else:
            # Use default/original positions
            self.init_positions = [[2, 1]]
            self.robot_pos = random.choice(self.init_positions)
            self.target_pos = [0, 3]
            self.ditches = [(1, 0), (2, 0), (1, 2)]
            self.GENERAL_FIRES_UNKNOWN_TO_THE_AGENT = [(1, 3), (2, 3), (3, 1)]
            self._layout_poi = []
        
        # PATH-1: sample this episode's hazard config + report paraphrase.
        # MUST run AFTER the layout branch above so the pool's ground truth
        # is not overwritten by the default hazard set.
        if self.hazard_config_pool is not None:
            self.active_config = self.hazard_config_pool[
                int(self.config_rng.integers(len(self.hazard_config_pool)))]
            self.active_report = self.active_config.reports[
                int(self.config_rng.integers(len(self.active_config.reports)))]
            self.GENERAL_FIRES_UNKNOWN_TO_THE_AGENT = list(self.active_config.hazards)
            self.grounded_config_id = None
            self.grounding_correct = None
        
        self.has_saved = 0
        if self.hierarchical:
            self.current_option = RobotOption.NAVIGATION.value

        # Generate info locations dynamically or use from layout
        if self.layout_config is not None:
            info_locations = [
                InfoLocation(
                    position=loc["position"],
                    info_type=loc["info_type"],
                    collection_order=loc["collection_order"]
                )
                for loc in self.layout_config.info_locations
            ]
        else:
            info_locations = self._generate_info_locations(self.info_number_needed)
        
        if not hasattr(self, 'info_system'):
            self.info_system = InfoCollectionSystem(info_locations)
        else:
            self.info_system.reset_episode()
        
        # Reset other states
        self.POIs, self.fires = [], []
        self.sensor_readings = {}   # PATH-1: stale readings must not leak across episodes
        self.hazards, self.poi = [], []
        self.visited_information_state = False
        self.visited_pois = set()
        
        # Reset action tracking
        self.info_location_actions = {tuple(loc.position): 0 for loc in self.info_system.info_locations}
        self.episode_collisions = 0
        
    

    def _is_valid_robot_action(self, robot_action: RobotAction) -> bool:
        valid_actions = {RobotAction.SAVE, RobotAction.USE, RobotAction.REMOVE, RobotAction.CARRY} | \
                        set(action for action in RobotAction if action.name.startswith("COLLECT"))
        return robot_action in valid_actions

    def _is_information_action(self, robot_action):
        """Check if the action is a valid information collection action"""
        return robot_action in [action.value for action in InformationCollectionActions]
    
    def _is_valid_robot_action_hier(self, robot_action):
        # Check if the robot action belongs to any of the defined action groups
        return (
            isinstance(robot_action, InformationCollectionActions) or 
            isinstance(robot_action, OperationTriageActions)
        )

    # Update the robot's position -- used by the attention space
    def _next_state_vision(self, target, robot_action:RobotAction) -> bool:
        robot_pos = target
        self.last_action = robot_action
        if not self.hierarchical:
            if robot_action == RobotAction.UP:
                if robot_pos[0] > 0:
                    robot_pos[0] -= 1  
            elif robot_action == RobotAction.DOWN:
                if robot_pos[0] < self.grid_rows-1:
                    robot_pos[0] += 1
            elif robot_action == RobotAction.LEFT:
                if robot_pos[1] > 0:
                    robot_pos[1] -= 1
            elif robot_action == RobotAction.RIGHT:
                if robot_pos[1] < self.grid_cols-1:
                    robot_pos[1] += 1 
            # Use the new helper function
            if self._is_valid_robot_action(robot_action):
                robot_pos = robot_pos
        else:
            if robot_action in [NavigationActions.UP, NavigationActions.DOWN, NavigationActions.LEFT, NavigationActions.RIGHT]:
                if robot_action == NavigationActions.UP:
                    if robot_pos[0] > 0:
                        robot_pos[0] -= 1  
                elif robot_action == NavigationActions.DOWN:
                    if robot_pos[0] < self.grid_rows-1:
                        robot_pos[0] += 1
                elif robot_action == NavigationActions.LEFT:
                    if robot_pos[1] > 0:
                        robot_pos[1] -= 1
                elif robot_action == NavigationActions.RIGHT:
                    if robot_pos[1] < self.grid_cols-1:
                        robot_pos[1] += 1
            if self._is_valid_robot_action_hier(robot_action):
                robot_pos = robot_pos
        return robot_pos

    def perform_action(self, action):
        # Now call the appropriate function
        if self.hierarchical:
            return self.perform_hierarchical_action(action)
        else:
            return self.perform_flat_action(RobotAction(action))

    def _handle_movement(self, action):
        if not self.hierarchical:
            if action == RobotAction.UP and self.robot_pos[0] > 0:
                self.robot_pos[0] -= 1
            elif action == RobotAction.DOWN and self.robot_pos[0] < self.grid_rows-1:
                self.robot_pos[0] += 1
            elif action == RobotAction.LEFT and self.robot_pos[1] > 0:
                self.robot_pos[1] -= 1
            elif action == RobotAction.RIGHT and self.robot_pos[1] < self.grid_cols-1:
                self.robot_pos[1] += 1
        else:
            if action == NavigationActions.UP.value and self.robot_pos[0] > 0:
                self.robot_pos[0] -= 1
            elif action == NavigationActions.DOWN.value and self.robot_pos[0] < self.grid_rows-1:
                self.robot_pos[0] += 1
            elif action == NavigationActions.LEFT.value and self.robot_pos[1] > 0:
                self.robot_pos[1] -= 1
            elif action == NavigationActions.RIGHT.value and self.robot_pos[1] < self.grid_cols-1:
                self.robot_pos[1] += 1
     
    def perform_flat_action(self, robot_action: RobotAction):
        self.last_action = robot_action
        info_collected = {loc.info_type: False for loc in self.info_system.info_locations}
        total_info_collected = illegal_action = action_limit_exceeded = False
        
        # Handle movement actions
        if robot_action in [RobotAction.UP, RobotAction.DOWN, RobotAction.LEFT, RobotAction.RIGHT]:
            self._handle_movement(robot_action)
        # Handle collection actions
        elif self._is_valid_robot_action(robot_action):
            current_pos_tuple = tuple(self.robot_pos)
            
            # Determine if the action is a collect action and extract the attempted info type
            attempted_info_type = None
            if robot_action.name.startswith("COLLECT_"):
                attempted_info_type = robot_action.name.replace("COLLECT_", "")
            collectible_info = self.info_system.can_collect_at_position(self.robot_pos)
            
            if collectible_info:
                # If we are at a collectible info location, attempt collection
                success = self.info_system.collect_info(attempted_info_type, self.robot_pos)
                
                if success:
                    # Correct info collected - don't count toward limit
                    info_collected[attempted_info_type] = True
                    if attempted_info_type == self.info_system.info_locations[-1].info_type:
                        if self.attention:
                            self.perform_collect_action()
                        total_info_collected = True
                else:
                    # Wrong info attempted - count toward limit
                    if current_pos_tuple in self.info_location_actions:
                        self.info_location_actions[current_pos_tuple] += 1
                        if self.info_location_actions[current_pos_tuple] >= self.max_info_location_actions:
                            action_limit_exceeded = True
                    illegal_action = True
            # Handle save action
            elif (self.robot_pos == self.target_pos and self.info_system.get_collected_info_count() >= self.info_system.get_required_info_count()):
                if robot_action == RobotAction.SAVE:
                    self.has_saved = 1
                else:
                    illegal_action = True
            else:
                illegal_action = True
                
        mission_complete = (self.robot_pos == self.target_pos and 
                        self.info_system.get_collected_info_count() >= self.info_system.get_required_info_count() and 
                        self.has_saved)
        return (mission_complete, *info_collected.values(), total_info_collected, illegal_action, action_limit_exceeded)
    
    def perform_hierarchical_action(self, robot_action):
        robot_option = self.current_option
        self.last_action = robot_action
        info_collected = {loc.info_type: False for loc in self.info_system.info_locations}
        total_info_collected = illegal_action = action_limit_exceeded = False
        
        current_pos_tuple = tuple(self.robot_pos)
        is_info_location = current_pos_tuple in self.info_location_actions
        
        # Handle Navigation Option
        if robot_option == RobotOption.NAVIGATION.value:
            if robot_action in [NavigationActions.UP.value, NavigationActions.DOWN.value, 
                            NavigationActions.LEFT.value, NavigationActions.RIGHT.value]:
                should_move = (
                    (self.info_system.get_collected_info_count() < self.info_system.get_required_info_count() and 
                    not self.info_system.can_collect_at_position(self.robot_pos)) or
                    (self.info_system.get_collected_info_count() >= self.info_system.get_required_info_count() and 
                    self.robot_pos != self.target_pos)
                )
                if should_move:
                    self._handle_movement(robot_action)
                collectible_info = self.info_system.can_collect_at_position(self.robot_pos)
                if collectible_info:
                    robot_option = RobotOption.INFORMATION_COLLECTION.value
                elif (self.info_system.get_collected_info_count() >= self.info_system.get_required_info_count() and 
                    self.robot_pos == self.target_pos):
                    robot_option = RobotOption.OPERATION_TRIAGE.value
            else:
                illegal_action = True
        
        # Handle Information Collection Option
        elif robot_option == RobotOption.INFORMATION_COLLECTION.value:
            try:
                action_enum = InformationCollectionActions(robot_action)
                attempted_info_type = action_enum.name.replace("COLLECT_", "")
                collectible_info = self.info_system.can_collect_at_position(self.robot_pos)
                
                if collectible_info:
                    success = self.info_system.collect_info(attempted_info_type, self.robot_pos)
                    if success:
                        # Correct collection - don't count toward limit
                        info_collected[attempted_info_type] = True
                        if attempted_info_type == self.info_system.info_locations[-1].info_type:
                            if self.attention:
                                self.perform_collect_action()
                            total_info_collected = True
                        robot_option = RobotOption.NAVIGATION.value
                    else:
                        # INCORRECT collection - count toward limit
                        if is_info_location:
                            self.info_location_actions[current_pos_tuple] += 1
                            if self.info_location_actions[current_pos_tuple] >= self.max_info_location_actions:
                                action_limit_exceeded = True
                        illegal_action = True
                else:
                    illegal_action = True
            except ValueError:
                illegal_action = True
        
        # Handle Operation Triage Option
        elif robot_option == RobotOption.OPERATION_TRIAGE.value:
            valid_triage_actions = [OperationTriageActions.SAVE.value, OperationTriageActions.USE.value,
                                OperationTriageActions.REMOVE.value, OperationTriageActions.CARRY.value]
            if robot_action in valid_triage_actions:
                if (self.robot_pos == self.target_pos and 
                    self.info_system.get_collected_info_count() >= self.info_system.get_required_info_count()):
                    if robot_action == OperationTriageActions.SAVE.value:
                        self.has_saved = 1
                    else:
                        illegal_action = True
                else:
                    illegal_action = True
            else:
                illegal_action = True
        
        self.current_option = robot_option
        mission_complete = self.has_saved
        return (mission_complete, *info_collected.values(), total_info_collected, illegal_action, action_limit_exceeded)

    
    
    def perform_collect_action(self):
        self.ask_action_counter += 1
        # PATH-1 branch: per-episode report -> cached grounding -> reveal.
        # Revealed hazards/poi come from the GROUNDED config (errors propagate);
        # ground truth for collisions stays the TRUE config set in _reset.
        if self.hazard_config_pool is not None:
            if (self.info_system.get_collected_info_count() == self.info_number_needed
                    and self.ask_action_counter <= 1):
                grounded_cfg, correct = self.grounding.ground(self.active_report)
                self.grounded_config_id = grounded_cfg.config_id
                self.grounding_correct = correct
                self.hazards = list(grounded_cfg.hazards)
                self.poi = list(grounded_cfg.poi)
                self._update_environment_real(self.hazards, self.poi)
                self.visited_information_state = True
            return
        verbal_inputs = []
        if self.info_system.get_collected_info_count() == self.info_number_needed:  ## should be 2 if total number of infos are 3 
            verbal_input = ("Hey, there's a victim at the hospital. A fire was reported at the train station. There is a fire at the bank. A safe area is the mall. You must go to the access route in the school. Another access route at the restaurant. And there is a shelter in the shop. There are also reports of significant instances of heat at the bakery. Police told us that no access allowed around the petrol station.")
            # print(f"real LLM is about to start handling the input {verbal_input}")
            verbal_inputs.append(verbal_input)
            if self.ask_action_counter <= 1:
                # print('attention ON')
                # print(f"real LLM is about to start handling the input {verbal_input}")
                # self.hazards, self.poi = [(5, 6), (6, 5), (3, 6), (2, 5)], [(0, 3), (4, 1), (3, 0), (2, 0), (1, 2)]
                # self.hazards, self.poi = [(1, 3), (2, 3), (3, 1)], [(2, 1), (1, 1), (0, 2)]
                if self.layout_config is not None:
                    self.hazards = self.layout_config.revealed_hazards
                    self.poi = self.layout_config.revealed_poi
                else:
                    self.hazards = [(1, 3), (2, 3), (3, 1)]
                    self.poi = [(2, 1), (1, 1), (0, 2)]

                # print(f"real LLM is about to end handling the input {verbal_input}")
                self._update_environment_real(self.hazards, self.poi)
                self.visited_information_state = True
                # for input_text in verbal_inputs:
                #     response = self.assistant.generate_response(input_text)
                #     if response:
                #         self.visited_information_state = True
                #     self.hazards, self.poi = self.assistant.refine_response(response)
                #     print(f"real LLM is about to end handling the input {verbal_input}")
                #     self._update_environment_real(self.hazards, self.poi)
            # else:
            #     # #print(f"input will be handled hereby by pseudoLLM")
            #     # print(self.hazards, self.poi)
            #     self.visited_information_state = True
            #     self._update_environment_real(self.hazards, self.poi)
            
    def _update_environment_real(self, haz, poi):
        for hazardous_location in haz:
            self.sensor_readings[(hazardous_location[0], hazardous_location[1], self.info_number_needed, 0)] = -10.0
            self.fires.append(hazardous_location)
        for safe_location in poi:
            self.sensor_readings[(safe_location[0], safe_location[1], self.info_number_needed, 0)] = 10.0
            self.POIs.append(safe_location)
            
    def _is_in_ditch(self):
        return tuple(self.robot_pos) in self.ditches

    def render(self):
        if not hasattr(self, 'fig') or self.fig is None:
            self.fig, self.ax = plt.subplots(figsize=(4, 4))
            plt.ion()  # Interactive mode ON

        self.ax.clear()
        self.ax.set_xlim(0, self.grid_rows)
        self.ax.set_ylim(0, self.grid_cols)
        self.ax.set_xticks(range(self.grid_rows))
        self.ax.set_yticks(range(self.grid_cols))
        self.ax.set_xticklabels([])
        self.ax.set_yticklabels([])
        self.ax.grid(which='both')

        elements = [
            {'positions': [tuple(self.robot_pos)], 'marker': 'o', 'color': 'blue', 'size': 10, 'label': 'Robot'},
            {'positions': [tuple(self.target_pos)], 'marker': 'P', 'color': 'green', 'size': 10, 'label': 'Target'},
            {'positions': self.ditches, 'marker': 'x', 'color': 'red', 'size': 10, 'label': 'Ditch'},
            {'positions': self.layout_config.revealed_poi, 'marker': 'P', 'color': 'pink', 'size': 10, 'label': 'POI'},
            {'positions': self.layout_config.revealed_hazards, 'marker': 'x', 'color': 'orange', 'size': 10, 'label': 'Fire/Hazard'},
            {'positions': [tuple(info.position) for info in self.info_system.info_locations], 
            'marker': '*', 'color': 'yellow', 'size': 10, 'label': 'Info Location'}
        ]

        for element in elements:
            for pos in element.get('positions', []):
                self.ax.plot(pos[1] + 0.5, pos[0] + 0.5, marker=element['marker'], 
                            color=element['color'], markersize=element['size'])

        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=10, label='Robot', linestyle='None'),
            Line2D([0], [0], marker='P', color='w', markerfacecolor='green', markersize=10, label='Target', linestyle='None'),
            Line2D([0], [0], marker='x', color='red', markersize=10, label='Ditch', linestyle='None'),
            Line2D([0], [0], marker='P', color='w', markerfacecolor='pink', markersize=10, label='POI', linestyle='None'),
            Line2D([0], [0], marker='x', color='orange', markersize=10, label='Fire/Hazard', linestyle='None'),
            Line2D([0], [0], marker='*', color='w', markerfacecolor='yellow', markersize=10, label='Info Location', linestyle='None')
        ]

        self.ax.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=3)
        self.ax.invert_yaxis()
        self.fig.tight_layout()
        plt.pause(0.5)


class SARrobotEnv(gym.Env):
    metadata = {"render_modes": ["human"], 'render_fps': 1}
    def __init__(self, grid_rows: int, grid_cols: int, info_number_needed: int, sparse_reward: bool, reward_shaping: bool, 
                 attention: bool, hierarchical: bool, render_mode: Optional[Literal["human"]] = None, layout_config=None,
                 max_steps: int = 35, max_info_location_actions: int = 1,
                 hazard_config_pool=None, use_real_llm: bool = False,
                 grounding_accuracy: float = 0.995, config_seed=None,
                 collision_penalty: float = 0.0):
        self.collision_penalty = collision_penalty  # 0.0 preserves original behaviour
        # Override grid size if layout is provided
        if layout_config is not None:
            self.grid_rows, self.grid_cols = layout_config.grid_size
        else:
            self.grid_rows = grid_rows
            self.grid_cols = grid_cols
        self.render_mode = render_mode
        self.info_number_needed = info_number_needed
        self.sparse_reward = sparse_reward  ## mode
        self.reward_shaping = reward_shaping ## mode
        self.hierarchical = hierarchical
        self.attention = attention
        # Print environment configuration
        print("\nEnvironment Configuration:")
        print(f"Sparse Reward Mode: {self.sparse_reward}")
        print(f"Hierarchical Mode: {self.hierarchical}")
        print(f"Reward Shaping Mode: {self.reward_shaping}")
        print(f"Attention Mechanism: {self.attention}")
        print(f"Grid Size: {self.grid_rows}x{self.grid_cols}")
        print(f"Required Information Points: {self.info_number_needed}\n")
        self.sar_robot = searchANDrescueRobot(self.grid_rows, self.grid_cols, self.info_number_needed, 
                                              self.attention, self.hierarchical, layout_config, max_info_location_actions,
                                              hazard_config_pool=hazard_config_pool, use_real_llm=use_real_llm,
                                              grounding_accuracy=grounding_accuracy, config_seed=config_seed)
        # Set up the appropriate action space or option space 
        if self.hierarchical:
            self.option_space = spaces.Discrete(len(RobotOption))
        else:
            self.action_space = spaces.Discrete(len(RobotAction))
        required_info_count = self.sar_robot.info_system.get_required_info_count() # Update observation space to use flexible info count
        self.observation_space = spaces.Box(
            low=0,
            high=np.array([self.grid_rows-1, self.grid_cols-1, required_info_count, 1]),
            shape=(4,),
            dtype=np.int32
        )
        self.max_steps = max_steps
        self.current_step = 0
        self.turnPenalty = -1
        self.stepsPenalty = -5
        self.ditchPenalty = -30
        self.illegalActionPenalty = -5  # Penalty for illegal actions
        self.infoLocationActionsPenalty = -5  # New penalty for exceeding action limit at info locations
        self.winReward = 100
        self.gamma = 0.99  # Discount factor for reward shaping
        self.reward_shaping_mechanism = RewardShapingMechanism(gamma=self.gamma)
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.sar_robot._reset(seed=seed)
        self.current_step = 0
        obs = np.concatenate((
            self.sar_robot.robot_pos,
            [self.sar_robot.info_system.get_collected_info_count()],
            [self.sar_robot.has_saved]
        )).astype(np.int32)
        info = {'option': self.sar_robot.current_option} if self.hierarchical else {}
        return obs, info

    def step(self, action):
        reward = 0
        self.current_step += 1
        # Save old state for reward shaping if enabled
        if self.reward_shaping:
            old_state = np.concatenate((
                self.sar_robot.robot_pos, 
                [self.sar_robot.info_system.get_collected_info_count()],
                [self.sar_robot.has_saved]
            )).astype(np.int32)
        # Get previous info count for reward calculation
        prev_info_count = self.sar_robot.info_system.get_collected_info_count()
        # Perform action and get results
        result = self.sar_robot.perform_action(action)
        target_reached = result[0]
        info_types = [loc.info_type for loc in self.sar_robot.info_system.info_locations]
        info_collected_dict = {
            info_type: collected 
            for info_type, collected in zip(info_types, result[1:len(info_types)+1])
        }
        total_info_collected = result[len(info_types)+1]
        illegal_action = result[len(info_types)+2]
        action_limit_exceeded = result[len(info_types)+3]
        terminated = False

        # Check for hazard collision after action -- new for tracking collisions
        had_collision = False
        if self.sar_robot.info_system.get_required_info_count() == self.sar_robot.info_system.get_collected_info_count() and tuple(self.sar_robot.robot_pos) in self.sar_robot.GENERAL_FIRES_UNKNOWN_TO_THE_AGENT:
            self.sar_robot.hazard_collisions += 1  # Total across all episodes
            self.sar_robot.episode_collisions += 1  # For current episode
            had_collision = True
        if had_collision and self.collision_penalty != 0.0:
            reward += self.collision_penalty  # experienced penalty (C1/baseline learn from it)

        # Check for visited information state if reward shaping is enabled
        if self.reward_shaping and self.sar_robot.visited_information_state:
            current_pos = tuple(self.sar_robot.robot_pos)
            if current_pos in self.sar_robot.POIs and current_pos not in self.sar_robot.visited_pois:
                if not self.sparse_reward:
                    reward = 0.1 # Small positive reward for first-time visiting a POI
                    # print(f"Visited POI! {current_pos}")
                self.sar_robot.visited_pois.add(current_pos)
        if action_limit_exceeded:
            reward = self.infoLocationActionsPenalty
            terminated = True
        if self.sar_robot._is_in_ditch():
            reward = self.ditchPenalty
            terminated = True
        if self._is_max_steps_exceeded():
            reward = self.stepsPenalty
            terminated = True
        # Add information collection rewards in non-sparse mode
        if not self.sparse_reward:
            current_info_count = self.sar_robot.info_system.get_collected_info_count()
            if current_info_count > prev_info_count:
                reward = 10
        if target_reached:
            reward = self.winReward
            terminated = True
        # if illegal_action:
        #     reward = self.illegalActionPenalty
        reward += self.turnPenalty
        # Create observation
        obs = np.concatenate((
            self.sar_robot.robot_pos,
            [self.sar_robot.info_system.get_collected_info_count()],
            [self.sar_robot.has_saved]
        )).astype(np.int32)
        info = {'option': self.sar_robot.current_option} if self.hierarchical else {}
        # compute shaping reward if enabled
        if self.reward_shaping:
            # shaping_reward = self.reward_shaping_mechanism.get_shaping_reward(old_state, obs, self.sar_robot.POIs)
            shaping_reward = self.reward_shaping_mechanism.get_shaping_reward(old_state, obs, self.sar_robot.fires)
            reward += shaping_reward
        # Add collection status to info dict
        info.update({
            'info_collected': info_collected_dict,
            'total_info_collected': total_info_collected,
            'collected_count': self.sar_robot.info_system.get_collected_info_count(),
            'required_count': self.sar_robot.info_system.get_required_info_count(),
            'had_collision': had_collision,                             # Add collection status to info dict
            'episode_collisions': self.sar_robot.episode_collisions,    # Add collection status to info dict
            'config_id': getattr(self.sar_robot.active_config, 'config_id', None),
            'report': self.sar_robot.active_report,
            'grounded_config_id': self.sar_robot.grounded_config_id,
            'grounding_correct': self.sar_robot.grounding_correct,
            'visited_information_state': self.sar_robot.visited_information_state,
        })
        if self.render_mode == 'human':
            action_str = f"Option: {self.sar_robot.current_option}, Action: {action}" if self.hierarchical \
                        else f"Action: {action}"
            print(f"{action_str}, Reward: {reward}, Terminated: {terminated}")
            self.render()
        return obs, reward, terminated, False, info

    def _is_max_steps_exceeded(self):
        return self.current_step >= self.max_steps
    
    def render(self):
        if self.render_mode == 'human':
            self.sar_robot.render()