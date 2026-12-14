import numpy as np
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from robot_utils import _get_action_name


class InformationPredictor:
    """
    Enhanced InformationPredictor that uses memory of previous interactions to guide predictions.
    
    Key Concepts:
    - Trajectory: Current episode's step-by-step history (within-episode context)
    - Memory: Long-term accumulation of experience across many episodes (cross-episode learning)
    
    This middleware uses LLM reasoning over accumulated experience in a zero-shot manner,
    bypassing traditional RL Q-table updates. It simulates online learning where the LLM
    "updates" its reasoning implicitly with each new example.
    
    Usage:
    - RL Agent: Uses internal self.episode_trajectory (accumulated during training)
    - Planner Agent: Passes explicit trajectory parameter (deterministic execution)
    """
    
    def __init__(self, model="qwen3"):
        """
        Initialize the LLM-based information predictor.
        
        Args:
            model: Name of the Ollama model to use (default: "qwen3")
        """
        self.llm = ChatOllama(model=model, temperature=0.1)
        
        # Cross-episode memory: Tracks location -> info type mappings
        self.collection_memory = {}  # {(row, col): {'attempts': [...], 'success': info_type or None}}
        
        # Within-episode trajectory: Tracks current episode's action sequence
        self.episode_trajectory = []  # List of {"state": [...], "action": int, "reward": float, ...}
        
        # Collection order tracking
        self.collection_order = []  # ["X", "Y", "Z", ...]

        prompt = ChatPromptTemplate.from_template(
    """You are an AI agent helping a search and rescue robot collect information.

Current State:
- Robot position: ({row}, {column})
- Information already collected: {collected_info_count} out of 3 types
- Mission saved: {has_saved}

Memory of Past Collection Attempts:
{memory_text}

Current Episode Trajectory:
{trajectory}

Your Task:
Based on the memory of past attempts and the current trajectory, predict which COLLECT action 
should be taken at the current location.

Important Rules:
1. Information must be collected in specific order: X → Y → Z
2. If collected_info_count=0, you need X. If =1, you need Y. If =2, you need Z.  
3. Use the memory to identify which locations have which information types
4. Check the current location against known mappings

Available actions: COLLECT_X, COLLECT_Y, COLLECT_Z

Response Format:
Output ONLY one of: COLLECT_X, COLLECT_Y, or COLLECT_Z
Do not include explanations or other text.
"""
)
        
       
        
        self.chain = prompt | self.llm | StrOutputParser()
    

    def record_attempt(self, location, info_type, success):
        """
        Record a collection attempt for cross-episode memory.
        Only stores UNIQUE outcomes to prevent prompt bloat.
        
        Args:
            location: Tuple (row, col) where attempt was made
            info_type: String (e.g., "X", "Y", "Z")
            success: Boolean indicating if collection succeeded
        """
        if location not in self.collection_memory:
            self.collection_memory[location] = {
                'success': None,  # The ONE info type that succeeded here
                'failures': set()  # Info types that failed (deduped)
            }
        
        if success:
            # Only record ONE successful type per location
            if self.collection_memory[location]['success'] is None:
                self.collection_memory[location]['success'] = info_type
                if info_type not in self.collection_order:
                    self.collection_order.append(info_type)
        else:
            # Track failures as a set (auto-deduplicates)
            self.collection_memory[location]['failures'].add(info_type)

    def format_memory_text(self):
        if not self.collection_memory:
            return "No previous collection attempts have been made."
        
        memory_text = "LEARNED LOCATION MAPPINGS:\n\n"
        memory_text += f"Progress: Successfully collected {', '.join(self.collection_order) if self.collection_order else 'nothing'} so far.\n\n"
        
        memory_text += "Confirmed locations:\n"
        for location, data in self.collection_memory.items():
            if data['success']:
                memory_text += f"  • Location {location} has information type {data['success']}\n"
                memory_text += f"    → Action to take here: COLLECT_{data['success']}\n"  # ← EXPLICIT!
            
        if any(data['failures'] for data in self.collection_memory.values()):
            memory_text += "\nKnown failures:\n"
            for location, data in self.collection_memory.items():
                if data['failures']:
                    failed = ', '.join(sorted(data['failures']))
                    memory_text += f"  • Location {location} does NOT have: {failed}\n"
                    memory_text += f"  • AVOID predicting these - they've already been tried!\n"  # ← EXPLICIT!
        
        return memory_text
    
    def record_step(self, state, action, next_state, reward, option=None):
        """
        Record a step in the current episode's trajectory.
        
        Args:
            state: Current state [row, col, collected_count, has_saved]
            action: Action taken (integer)
            next_state: Resulting state
            reward: Reward received
            option: High-level option/task (for hierarchical agents)
        """
        self.episode_trajectory.append({
            "state": state,
            "action": action,
            "next_state": next_state,
            "reward": reward,
            "option": option
        })
    
    def reset_episode(self):
        """Reset trajectory at the start of a new episode (RL only)."""
        self.episode_trajectory = []
    
    
    def format_trajectory(self, trajectory=None):
        """
        Format trajectory for LLM context (works for BOTH RL and Planner).
        
        Args:
            trajectory: Optional explicit trajectory list (Planner uses this)
                       If None, uses self.episode_trajectory (RL uses this)
        
        Returns:
            String describing the current episode's action sequence
        """
        # Determine which trajectory to use
        traj_data = trajectory if trajectory is not None else self.episode_trajectory
        
        if not traj_data:
            return "No actions have been taken in the current episode yet."
        
        trajectory_text = "CURRENT EPISODE TRAJECTORY:\n\n"
        trajectory_text += "This shows your recent actions, their outcomes, and rewards:\n\n"
        
        # Only include last 25 steps to keep prompt manageable
        recent_steps = traj_data[-25:] if len(traj_data) > 25 else traj_data
        
        current_collected = 0  # Track information collection state
        
        for i, step in enumerate(recent_steps):
            # Handle BOTH RL format and Planner format
            if 'state' in step and isinstance(step.get('state'), (list, tuple, np.ndarray)) and len(step['state']) >= 4:
                # RL format: {"state": [row, col, collected, saved], "action": int, ...}
                state = step["state"]
                position = f"({state[0]}, {state[1]})"
                collected_count = state[2]
                has_saved = "Yes" if state[3] == 1 else "No"
                
                action = step["action"]
                option = step.get("option")
                action_name = _get_action_name(option, action)
                
                reward = step.get("reward", 0)
            else:
                # Planner format: {"action": "Navigate UP", "state": [row, col], "outcome": "→ (1,1)"}
                action_name = step.get("action", "Unknown")
                state_pos = step.get("state", [0, 0])
                position = f"({state_pos[0]}, {state_pos[1]})" if isinstance(state_pos, (list, tuple)) else str(state_pos)
                
                # Planner doesn't track collected_count in trajectory, use current state
                collected_count = "?"
                has_saved = "?"
                reward = None
            
            trajectory_text += f"Step {i+1}:\n"
            trajectory_text += f"  • Position: {position}\n"
            
            if collected_count != "?":
                trajectory_text += f"  • Information collected: {collected_count}/6\n"
                trajectory_text += f"  • Victim saved: {has_saved}\n"
            
            trajectory_text += f"  • Action taken: {action_name}\n"
            
            # Interpret the reward and action outcome (RL has rewards, Planner has outcomes)
            if "COLLECT" in action_name and action_name != "COLLECT_NONE":
                info_type = action_name.split("_")[1] if "_" in action_name else "?"
                
                if reward is not None and reward > 0:
                    trajectory_text += f"  • Result: SUCCESS ✓ (Reward: +{reward})\n"
                    trajectory_text += f"  • Learned: Location {position} has information type {info_type}.\n"
                    if collected_count != "?":
                        current_collected = collected_count
                elif reward is not None and reward <= 0:
                    trajectory_text += f"  • Result: FAILURE ✗ (Reward: {reward})\n"
                    
                    # Interpret the failure with collection state context
                    expected_type = ["X", "Y", "Z", "A", "B", "C"][current_collected] if current_collected < 6 else None
                    if info_type == expected_type:
                        trajectory_text += f"  • Learned: Location {position} definitely does NOT have information type {info_type}.\n"
                    else:
                        trajectory_text += f"  • Context: Collection failed because {info_type} was attempted out of sequence (needed {expected_type}).\n"
                else:
                    # Planner format: use outcome
                    outcome = step.get("outcome", "")
                    if "Success" in outcome or "✓" in outcome:
                        trajectory_text += f"  • Result: SUCCESS ✓\n"
                        trajectory_text += f"  • Learned: Location {position} has information type {info_type}.\n"
                    elif "Fail" in outcome or "✗" in outcome:
                        trajectory_text += f"  • Result: FAILURE ✗\n"
                    else:
                        trajectory_text += f"  • Result: {outcome}\n"
            else:
                # Movement or other actions
                if reward is not None:
                    trajectory_text += f"  • Result: Action completed (Reward: {reward})\n"
                else:
                    outcome = step.get("outcome", "completed")
                    trajectory_text += f"  • Result: {outcome}\n"
            
            trajectory_text += "\n"
        
        return trajectory_text
    
    def predict(self, state, env, trajectory=None):
        """
        Predict the next action based on current state and memory.
        
        Args:
            state: Current state [row, col, collected_count, has_saved]
            env: Environment reference
            trajectory: Optional explicit trajectory (Planner uses this)
                       If None, uses self.episode_trajectory (RL uses this)
        
        Returns:
            predicted_action: String containing the predicted action
            is_correct: Boolean indicating if the prediction was correct
        """
        state = list(state)
        current_pos = (state[0], state[1])
        collected_count = state[2]
        
        # Determine what has been collected and what should be collected next
        info_types = ["X", "Y", "Z", "A", "B", "C"]
        collected_info_text = ", ".join(self.collection_order) if self.collection_order else "None"
        
        if collected_count < len(info_types):
            next_info = info_types[collected_count]
        else:
            next_info = "All information collected"
        
        # Format memory and trajectory for the prompt
        memory_text = self.format_memory_text()
        trajectory_text = self.format_trajectory(trajectory)  # ← UPDATED: Pass explicit trajectory
        
        # Print what's being sent to the LLM
        GREEN = "\033[92m"
        RESET = "\033[0m"
        print(f"{GREEN}\n==== Formatted LLM Input ====")
        print(f"Current state: [row={state[0]}, column={state[1]}, collected_info_count={state[2]}, has_saved={state[3]}]")
        print("\nMemory of collection attempts in the past episodes:")
        print(memory_text)
        print("\nTrajectory in the current episode:")
        print(trajectory_text)
        print(f"===========================\n{RESET}")
        
        # Get prediction from LLM model
        predicted_action = self.chain.invoke({
            "row": state[0],
            "column": state[1],
            "collected_info_count": state[2],
            "has_saved": state[3],
            "memory_text": memory_text,
            "trajectory": trajectory_text
        })
        print(f"Predicted action: {predicted_action} at state {state}")
        
        # Clean up predicted action
        predicted_action = predicted_action.strip()
        
        # Extract action name if embedded in text
        if "COLLECT_" in predicted_action:
            start_idx = predicted_action.find("COLLECT_")
            end_idx = start_idx + 8
            if predicted_action[start_idx:].find(" ") > 0:
                end_idx = start_idx + predicted_action[start_idx:].find(" ")
            predicted_action = predicted_action[start_idx:end_idx+1]
        
        # Check if prediction is correct
        is_correct = False
        info_locations = env.sar_robot.info_system.info_locations
        for location in info_locations:
            if (current_pos == tuple(location.position) and 
                collected_count == location.collection_order and 
                predicted_action == f'COLLECT_{location.info_type}'):
                is_correct = True
                break
        
        return predicted_action, is_correct