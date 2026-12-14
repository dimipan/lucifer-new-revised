import os
import json
import time
import numpy as np
try:
    import tensorflow as tf
except ImportError:  # keep pipeline runnable without TF (TensorBoard optional)
    tf = None
import numpy as np
from typing import Dict, Union
from tqdm.auto import tqdm
from shaping_mechanisms import AttentionSpace, ActionToggleMechanism
from robot_utils import _get_action_name

### THIS IS THE MAIN FLAT AGENT ------------------------------
class LearningAgentFlat:
    def __init__(self, env, ALPHA, GAMMA, EPSILON_MAX, DECAY_RATE, EPSILON_MIN, log_rewards_dir=None, learned_policy_dir=None,
                 use_llm=False,
                 use_attention=False,
                 use_action_toggle=False,
                 llm_model=None):
        """
        Initialize the Q-learning agent with optional enhancements.
        
        Args:
            env: The environment
            alpha: Learning rate
            gamma: Discount factor
            epsilon_max: Initial exploration rate
            decay_rate: Epsilon decay rate
            epsilon_min: Minimum exploration rate
            log_rewards_dir: Directory for logging rewards
            learned_policy_dir: Directory for saving learned policies
            use_llm: Whether to use LLM-based prediction
            use_attention: Whether to use attention mechanism
            use_action_toggle: Whether to use action toggle mechanism
            llm_model: LLM model to use for action predicton (if use_llm is True)
        """
        # base parameters
        self.env = env
        self.log_rewards_dir = log_rewards_dir
        self.learned_policy_dir = learned_policy_dir 
        self.ALPHA = ALPHA
        self.GAMMA = GAMMA 
        self.EPSILON_MAX = EPSILON_MAX
        self.EPSILON = EPSILON_MAX
        self.DECAY_RATE = DECAY_RATE
        self.EPSILON_MIN = EPSILON_MIN

        # Optional enhancements (mechanisms)
        self.use_llm = use_llm
        self.use_attention = use_attention
        self.use_action_toggle = use_action_toggle

        # initialise state space
        self.num_states = (self.env.observation_space.high[0] + 1, 
                           self.env.observation_space.high[1] + 1, 
                           self.env.observation_space.high[2] + 1,
                           self.env.observation_space.high[3] + 1)  # 7*7*4*2
        
        # Initialize Q-table only if action_space exists
        if hasattr(self.env, 'action_space'):
            self.Q_table = np.zeros((*self.num_states, self.env.action_space.n))
        else:
            self.Q_table = None
        
        # Initialize TensorBoard writer if log_rewards_dir is provided
        if self.log_rewards_dir:
            self.writer = tf.summary.create_file_writer(log_rewards_dir) if tf is not None else None

        # Initialize tracking variables
        self.save_interval = 500  # Save Q-table every 500 episodes
        self.exploration_count = 0  # Exploration counter
        self.exploitation_count = 0 # exploitation counter
        self.successful_episodes = 0  # Count of episodes where mission was completed
        self.info_collection_completed = 0  # Count of episodes where all required info was collected
        self.required_info_count = self.env.sar_robot.info_system.get_required_info_count()

        # Initialize exploration statistics per information location (useful for tracking exploration actions on these locations)
        self.predictor_stats = {
            tuple(loc.position): {
                'calls': 0,
                'successes': 0,
                'collection_order': loc.collection_order,
                'info_type': loc.info_type
            }
            for loc in self.env.sar_robot.info_system.info_locations
        }

        # Initialise LLM predictor if needed
        if self.use_llm:
            from LLM_InformationPredictor import InformationPredictor  # lazy: needs langchain/ollama
            self.info_predictor = InformationPredictor(model=llm_model)
            self.llm_call_times = []
            self.total_llm_calls = 0
            self.total_llm_time = 0
        
        # Initialise attention space mechanism if needed
        if self.use_attention:
            self.attention_space = AttentionSpace(self.env) # instantiate attention space
            self.input_received = False
            self.episode_exploit_mode = False  # Flag to indicate if the agent is in exploit mode for the current episode
            self.global_epsilon_exploit = False  # Flag to indicate if the agent is in exploit mode for the entire training
        
        if self.use_action_toggle:
            self.action_toggle = ActionToggleMechanism(self.env)
            self.input_received = False

    
    def save_learned_policy(self, episode: Union[int, str], manager=None, workers=None):
        """Save Q-tables for either flat or hierarchical agent"""
        if not self.learned_policy_dir:
            return
        if not os.path.exists(self.learned_policy_dir):
            os.makedirs(self.learned_policy_dir)
        if manager is None or workers is None:  # Flat agent
            filename = os.path.join(self.learned_policy_dir, f'q_table_episode_{episode}.npy')
            np.save(filename, self.Q_table)
            # print(f"Flat Q-table saved at episode {episode}")
        else:  # Hierarchical agent
            # Save manager Q-table
            manager_filename = os.path.join(self.learned_policy_dir, 
                                          f'manager_q_table_episode_{episode}.npy')
            np.save(manager_filename, manager.Q_table)
            # Save worker Q-tables
            for option, worker in workers.items():
                worker_filename = os.path.join(self.learned_policy_dir, 
                                             f'worker_{option}_q_table_episode_{episode}.npy')
                np.save(worker_filename, worker.Q_table)
            # print(f"Hierarchical Q-tables saved at episode {episode}")
    
    @staticmethod
    def load_learned_policy(config_file: str) -> Dict:
        """Load Q-tables based on configuration file"""
        with open(config_file, 'r') as file:
            config = json.load(file)
        loaded_policies = {}
        # Load flat Q-table if specified
        if 'flat_q_table_file' in config:
            filepath = os.path.expandvars(config['flat_q_table_file'])
            if os.path.exists(filepath):
                loaded_policies['flat'] = np.load(filepath)
            else:
                raise FileNotFoundError(f"No flat Q-table found at {filepath}")
        # Load hierarchical Q-tables if specified
        if 'hierarchical_q_tables' in config:
            hierarchical_tables = {}
            for key, filepath in config['hierarchical_q_tables'].items():
                expanded_path = os.path.expandvars(filepath)
                if os.path.exists(expanded_path):
                    hierarchical_tables[key] = np.load(expanded_path)
                else:
                    raise FileNotFoundError(f"No Q-table found at {expanded_path}")
            loaded_policies['hierarchical'] = hierarchical_tables
        return loaded_policies


    def _standard_epsilon_greedy_policy(self, state, valid_actions=None): # Epsilon-greedy policy
        """Standard epsilon-greedy policy with optional LLM predictor call"""
        # if valid actions are provided (meaning we are toggling the action space), use them instead of all actions
        if valid_actions is None:
            valid_actions = list(range(self.env.action_space.n))

        if np.random.rand() < self.EPSILON:
            self.exploration_count += 1

            # Check if we're at an info location during exploration
            if self.env.sar_robot.info_system.is_at_info_location(state):
                current_pos = tuple([state[0], state[1]])
                # print(f"\n** At info location {current_pos} **")
                if current_pos in self.predictor_stats:
                    self.predictor_stats[current_pos]['calls'] += 1
                
                ### Case where LLM predictor is ON -----------
                # Use LLM to predict action if enabled
                if self.use_llm:
                    start_time = time.time()
                    predicted_action, is_correct = self.info_predictor.predict(state, self.env) # Get prediction from InformationPredictor - is_correct tells us if this matches ground truth
                    end_time = time.time()

                    elapsed_time = end_time - start_time
                    self.llm_call_times.append(elapsed_time)
                    self.total_llm_calls += 1
                    self.total_llm_time += elapsed_time

                    if predicted_action != 'NONE':
                        action_index = self.env.sar_robot.info_system.get_collection_action_index(predicted_action, hierarchical=False)
                        if action_index is not None and action_index in valid_actions: # update success statistics
                            if is_correct and current_pos in self.predictor_stats:
                                self.predictor_stats[current_pos]['successes'] += 1

                            if predicted_action.startswith("COLLECT_"):  # Extract info type from the action name
                                info_type = predicted_action.replace("COLLECT_", "")
                                self.info_predictor.record_attempt(current_pos, info_type, is_correct) # Record attempt for cross-episodic memory InformationPredictor

                            return action_index
                ### Case where LLM predictor is ON -----------

                # Default random exploration for info location
                selected_action = np.random.choice(valid_actions) # Explore: choose a random action
                action_name = _get_action_name(None, selected_action)
                is_correct = False
                info_locations = self.env.sar_robot.info_system.info_locations
                for location in info_locations:
                    if (current_pos == tuple(location.position) and 
                        state[2] == location.collection_order and 
                        action_name == f'COLLECT_{location.info_type}'):
                        is_correct = True
                        break
                # update success statistics
                if is_correct and current_pos in self.predictor_stats:
                    self.predictor_stats[current_pos]['successes'] += 1
                return selected_action
            return np.random.choice(valid_actions) # Explore: choose a random action # Explore: choose a random action
        else:
            self.exploitation_count += 1
            if len(valid_actions) == self.env.action_space.n:
                return np.argmax(self.Q_table[state]) # Exploit: choose the action with max Q-value from all actions 
            else:
                # Exploit: choose best action from valid actions only
                q_values = [self.Q_table[state][a] for a in valid_actions]
                return valid_actions[np.argmax(q_values)]
    
    
    def _epsilon_greedy_policy(self, state): # Epsilon-greedy policy used by the agents
        """
        Epsilon-greedy policy with optional enhancements:
        - LLM prediction when at info locations
        - Attention-based exploitation after info collection
        - Action toggle to avoid dangerous states
        """
        # Check if we should use action toggle to filter available actions
        if self.use_action_toggle and self.env.sar_robot.visited_information_state:
            valid_actions = self.action_toggle.get_valid_actions(state) # Get the valid actions for this state (excluding those leading to fires)
            # print(f"Valid actions: {valid_actions} at state {state}")
            # if len(valid_actions) == self.env.action_space.n:
                # print(f"This {state} is no adjacent to any danger and has the original action space")
            return self._standard_epsilon_greedy_policy(state, valid_actions)
        
        # Handle attention mechanism logic
        elif self.use_attention:
            if self.global_epsilon_exploit:
                if not self.env.sar_robot.visited_information_state:
                    return self._standard_epsilon_greedy_policy(state)

                else:
                    self.exploitation_count += 1
                    return np.argmax(self.Q_table[state]) # Exploit: choose the action with max Q-value
            else:
                if not self.episode_exploit_mode:
                    return self._standard_epsilon_greedy_policy(state)
                else:
                    # Exploit: choose action with max Q-value
                    self.exploitation_count += 1
                    return np.argmax(self.Q_table[state])
                             
        # Standard epsilon-greedy with LLM if enabled
        else:
            return self._standard_epsilon_greedy_policy(state)
        
    
    def _get_state(self, observation): # Get state from observation
        return tuple(observation)

    def _decay_epsilon(self, episodes): # Decay epsilon
        if self.EPSILON > 0.1:
            self.EPSILON -= self.DECAY_RATE/episodes
        else:
            self.EPSILON = self.EPSILON_MIN
        return self.EPSILON
    
    def _decay_epsilon_exploit(self):
        """Set very low epsilon for exploit mode"""
        self.EPSILON = 0.005
        return self.EPSILON
    
    def _update_attention(self, sensor_readings):
        """Update attention space based on sensor readings (when attention mechanism is used)"""
        if not self.use_attention:
            return
        changed_states = self.attention_space._identify_changed_states(sensor_readings)
        # print(f"Changed states: {changed_states}\n")
        if changed_states:
            for state in changed_states:
                self.attention_space._update_attention_space(state, sensor_readings)
            self.attention_space._apply_attention_to_q_table(self.Q_table)
 
    def _update(self, state, action, reward, next_state): ## normal Q-learning update
        """
        Update Q-values with various enhancements:
        - Standard Q-learning update
        - Action toggle-aware update
        """
        if self.use_action_toggle and self.env.sar_robot.visited_information_state:
            valid_next_actions = self.action_toggle.get_valid_actions(next_state)

            # calculate the target Q-value using the valid actions only
            next_q_values = [self.Q_table[next_state][a] for a in valid_next_actions]
            best_next_action = valid_next_actions[np.argmax(next_q_values)]

            # update the Q-table
            td_target = reward + self.GAMMA * self.Q_table[next_state][best_next_action]
            td_error = td_target - self.Q_table[state][action]
            self.Q_table[state][action] += self.ALPHA * td_error

        else:
            # Q-learning update
            best_next_action = np.argmax(self.Q_table[next_state])
            td_target = reward + self.GAMMA * self.Q_table[next_state][best_next_action]
            td_error = td_target - self.Q_table[state][action]
            self.Q_table[state][action] += self.ALPHA * td_error
    
    # Execute one step of the Q-learning algorithm
    def _do_q_learning(self, state):
        action = self._epsilon_greedy_policy(state)
        obs_, reward, terminated, _, info = self.env.step(action)
        next_state = self._get_state(obs_)

        if self.use_llm:
            self.info_predictor.record_step(state, action, next_state, reward) # Just record the step in the trajectory for InformationPredictor

        self._update(state, action, reward, next_state)
        return next_state, reward, terminated, info, {
            "action": action, 
            "action_name": _get_action_name(None, action)}
    
    def train(self, num_episodes):
        total_rewards_per_episode = np.zeros(num_episodes)
        total_steps_per_episode = np.zeros(num_episodes)
        Rewards, steps_cnt, episode_return_Q = 0, 0, 0

        # For tracking success rates
        successful_episodes = 0
        info_collection_completed_episodes = 0

        # Add tracking variables for hazard collisions -- new
        successful_episode_collisions = 0
        successful_episodes_with_collisions = 0
        collision_counts_successful = []

        for episode in tqdm(range(num_episodes)):

            if self.use_attention:
                self.episode_exploit_mode = False  # Reset exploit mode for each episode
            
            if episode % 100 == 0:
                print(f"episode: {episode} | reward: {Rewards} | epsilon: {self.EPSILON}")
            
            if self.use_llm:
                # Reset episode-specific trajectory at the start of each episode
                self.info_predictor.reset_episode()

            # Save Q-tables periodically
            if self.learned_policy_dir and episode > 0 and episode % self.save_interval == 0:
                self.save_learned_policy(episode)

            obs, _ = self.env.reset(seed=episode)
            s = self._get_state(obs)
            terminated = False
            Rewards, steps_cnt, episode_return_Q = 0, 0, 0

            # Episode-specific tracking
            episode_mission_completed = False
            episode_info_collected = False
            while not terminated:
                
                if self.env.sar_robot.visited_information_state: # Check if we have new sensor readings and update attention/action toggle

                    # Update action toggle mechanism if enabled
                    if self.use_action_toggle and not self.input_received: # Update action toggle mechanism when fires are discovered
                        self.action_toggle.update_from_sensor_readings(self.env.sar_robot.sensor_readings)
                        self.input_received = True
                        print(f"Updated action toggle with fire information at episode {episode}")
                    
                     # Update attention mechanism if enabled
                    if self.use_attention and not self.input_received: # Check if we have new sensor readings and update attention
                        self._update_attention(self.env.sar_robot.sensor_readings)
                        print("=============================================")
                        self.input_received = True
                        print(f"Updated attention space with new information at episode {episode}")

                    # Set exploit mode for attention
                    if self.use_attention and not self.global_epsilon_exploit:
                        self.episode_exploit_mode = True

                s_, r, terminated, info, step_info = self._do_q_learning(s)
                # print(f'state: {s} | action: {step_info["action"]} - {step_info["action_name"]} | reward: {r} | next state: {s_} | done: {terminated}')
                Rewards += r
                episode_return_Q += r
                s = s_
                steps_cnt += 1

                # Check if the episode completed successfully
                if terminated and self.env.sar_robot.has_saved == 1:
                    episode_mission_completed = True
                    successful_episodes += 1
                
                # Check if all required information was collected
                if self.env.sar_robot.info_system.get_collected_info_count() >= self.required_info_count and not episode_info_collected:
                    episode_info_collected = True
                    info_collection_completed_episodes += 1

            # After episode completes, check if successful and track collisions -- new
            if episode_mission_completed:
                episode_collision_count = self.env.sar_robot.episode_collisions
                collision_counts_successful.append(episode_collision_count)
                successful_episode_collisions += episode_collision_count
                if episode_collision_count > 0:
                    successful_episodes_with_collisions += 1

            # Log the rewards and steps to Tensorboard
            if self.log_rewards_dir:
                with self.writer.as_default():
                    tf.summary.scalar('Episode Return', Rewards, step=episode)
                    tf.summary.scalar('Steps per Episode', steps_cnt, step=episode)
                    if episode_mission_completed:
                        tf.summary.scalar('Collisions in Successful Episode', self.env.sar_robot.episode_collisions, step=episode)
            
            # Update epsilon
            if self.use_attention and self.global_epsilon_exploit:
                # For attention with global exploit
                if not self.env.sar_robot.visited_information_state:
                    self.EPSILON = self._decay_epsilon(num_episodes)
                else:
                    self.EPSILON = self._decay_epsilon_exploit()
            else:
                # Standard epsilon decay
                self.EPSILON = self._decay_epsilon(num_episodes)
            
            total_rewards_per_episode[episode] = Rewards
            total_steps_per_episode[episode] = steps_cnt
            
        # Save final Q-tables
        if self.learned_policy_dir:
            self.save_learned_policy(num_episodes)

        # Calculate success rates
        mission_success_rate = (successful_episodes / num_episodes) * 100
        info_collection_success_rate = (info_collection_completed_episodes / num_episodes) * 100

        # Calculate collision metrics -- new
        collision_rate_successful = 0
        avg_collisions_per_success = 0
        mission_success_no_collisions_rate = 0
        if successful_episodes > 0:
            collision_rate_successful = (successful_episodes_with_collisions / successful_episodes) * 100
            avg_collisions_per_success = successful_episode_collisions / successful_episodes
            # Calculate mission success rate without collisions -- new
            mission_success_no_collisions_rate = ((successful_episodes - successful_episodes_with_collisions) / num_episodes) * 100
        ## -- new

        # Get collection statistics from the environment
        collection_stats = self.env.sar_robot.info_system.get_collection_stats()
        collection_success_rate = self.env.sar_robot.info_system.get_collection_success_rate()

        # Calculate exploration-specific collection success rate statistics -- new
        total_exploration_calls = sum(stats['calls'] for stats in self.predictor_stats.values())
        total_exploration_successes = sum(stats['successes'] for stats in self.predictor_stats.values())
        exploration_success_rate = (total_exploration_successes / max(1, total_exploration_calls)) * 100
        
        # Store metrics in dictionary for return
        metrics = {
            'total_exploration_actions': self.exploration_count,
            'total_exploitation_actions': self.exploitation_count,
            'exploration_exploitation_ratio': (
                self.exploration_count
                / (self.exploration_count + self.exploitation_count)
                if (self.exploration_count + self.exploitation_count) > 0
                else 0.0
            ),
            'average_reward_per_episode': np.mean(total_rewards_per_episode),
            'average_steps_per_episode': np.mean(total_steps_per_episode),
            'best_episode_reward': np.max(total_rewards_per_episode),
            'worst_episode_reward': np.min(total_rewards_per_episode),
            'mission_success_rate': mission_success_rate,
            'info_collection_success_rate': info_collection_success_rate,
            'collection_success_rate': collection_success_rate,
            'collection_stats': collection_stats,
            'total_hazard_collisions_in_successful_episodes': successful_episode_collisions, ## -- new
            'successful_episodes_with_collisions': successful_episodes_with_collisions, ## -- new
            'collision_rate_in_successful_episodes': collision_rate_successful, ## -- new
            'average_collisions_per_successful_episode': avg_collisions_per_success, ## -- new
            'collision_counts_per_successful_episode': collision_counts_successful, ## -- new
            'mission_success_no_collisions_rate': mission_success_no_collisions_rate,
            'llm_active': False,  # Flag indicating this was not an LLM-based agent
            'attention_active': self.use_attention,
            'action_toggle_active': self.use_action_toggle,
            'predictor_stats': {
                'total_calls': total_exploration_calls,
                'total_successes': total_exploration_successes,
                'overall_success_rate': exploration_success_rate,
                'by_location': self.predictor_stats
            }
        }

        # Add LLm-specific metrics if LLM is used
        if self.use_llm:
            # Calculate LLM timing statistics
            avg_llm_time = 0
            min_llm_time = 0
            max_llm_time = 0
            if self.llm_call_times:
                avg_llm_time = self.total_llm_time / self.total_llm_calls if self.total_llm_calls > 0 else 0
                min_llm_time = min(self.llm_call_times) if self.llm_call_times else 0
                max_llm_time = max(self.llm_call_times) if self.llm_call_times else 0
            
            metrics['collection_memory'] = self.info_predictor.collection_memory
            metrics['llm_timing'] = {
                'total_calls': self.total_llm_calls,
                'total_time': self.total_llm_time,
                'average_time_per_call': avg_llm_time,
                'min_time': min_llm_time,
                'max_time': max_llm_time
            }
        
        # print finla statistics
        self._print_training_statistics(metrics, successful_episodes)

        return total_rewards_per_episode, total_steps_per_episode, metrics


    def _print_training_statistics(self, metrics, successful_episodes):
        # Print final statistics
        print("\nTraining Complete!")

        print("\nExploration and Exploitation Statistics:")
        print(f"Total exploration actions: {self.exploration_count}")
        print(f"Total exploitation actions: {self.exploitation_count}")
        total_actions = self.exploration_count + self.exploitation_count
        exploration_ratio = (
            self.exploration_count / total_actions
            if total_actions > 0 else 0.0
        )
        print(
            f"Final exploration/exploitation ratio: "
            f"{exploration_ratio:.2f}"
        )

        print("\nInformation Collection Statistics:") # Print training-wide collection statistics
        self.env.sar_robot.info_system.print_collection_stats()

        print("\nExploration Collection Statistics by Location:")
        for pos, stats in self.predictor_stats.items():
            success_rate = (stats['successes'] / max(1, stats['calls'])) * 100
            print(f"\nLocation {pos} (Info {stats['info_type']}, Collection Order {stats['collection_order']}):")
            print(f"  Predictor calls: {stats['calls']}")
            print(f"  Successful predictions: {stats['successes']}")
            print(f"  Success rate: {success_rate:.1f}%")

        total_exploration_calls = sum(stats['calls'] for stats in self.predictor_stats.values())
        total_exploration_successes = sum(stats['successes'] for stats in self.predictor_stats.values())
        exploration_success_rate = (total_exploration_successes / max(1, total_exploration_calls)) * 100
        print(f"\nTotal predictor calls across all locations: {total_exploration_calls}")
        print(f"Total successful predictions: {total_exploration_successes}")
        print(f"Overall predictor success rate: {exploration_success_rate:.1f}%")

        print("\nTask Success Rates:")
        print(f"Information collection success rate: {metrics['info_collection_success_rate']:.2f}%")
        print(f"Overall mission success rate: {metrics['mission_success_rate']:.2f}%")

        print("\nHazard Collision Statistics (Successful Episodes):")
        print(f"Total hazard collisions in successful episodes: {metrics['total_hazard_collisions_in_successful_episodes']}")
        print(f"Number of successful episodes with collisions: {metrics['successful_episodes_with_collisions']} out of {successful_episodes}")
        print(f"Collision rate in successful episodes: {metrics['collision_rate_in_successful_episodes']:.2f}%")
        print(f"Average collisions per successful episode: {metrics['average_collisions_per_successful_episode']:.2f}")
        print(f"Mission success rate *without collisions*: {metrics['mission_success_no_collisions_rate']:.2f}%")

        print("\nTraining Summary:")
        print(f"Average reward per episode: {metrics['average_reward_per_episode']:.2f}")
        print(f"Average steps per episode: {metrics['average_steps_per_episode']:.2f}")
        print(f"Best episode reward: {metrics['best_episode_reward']:.2f}")
        print(f"Worst episode reward: {metrics['worst_episode_reward']:.2f}")

        # Print LLM-specific statistics if enabled
        if self.use_llm:
            print("\nLLM Timing Statistics:")
            print(f"Total LLM calls: {metrics['llm_timing']['total_calls']}")
            print(f"Total LLM time: {metrics['llm_timing']['total_time']:.2f} seconds")
            print(f"Average time per LLM call: {metrics['llm_timing']['average_time_per_call']:.4f} seconds")
            print(f"Min time per call: {metrics['llm_timing']['min_time']:.4f} seconds")
            print(f"Max time per call: {metrics['llm_timing']['max_time']:.4f} seconds")

            print("\nFinal Collection Memory:")
            for loc, data in self.info_predictor.collection_memory.items():
                print(f"Location {loc}: {data}")
            print(f"Final collection order: {self.info_predictor.collection_order}")
        
### THIS IS THE MAIN FLAT AGENT ------------------------------