import numpy as np
import time
try:
    import tensorflow as tf
except ImportError:
    tf = None
from tqdm.auto import tqdm
from shaping_mechanisms import AttentionSpace, ActionToggleMechanism, PriorBiasMechanism
from agents import LearningAgentFlat
from robot_utils import RobotOption, _get_action_name


### THIS IS THE MAIN HIERARCHICAL AGENT ------------------------------
class LearningAgentHierarchical(LearningAgentFlat):
    def __init__(self, env, action_space_size, ALPHA, GAMMA, EPSILON_MAX, DECAY_RATE, EPSILON_MIN, log_rewards_dir=None, learned_policy_dir=None,
                 use_llm=False,
                 use_attention=False,
                 use_action_toggle=False,
                 llm_model=None):
        super().__init__(env, ALPHA, GAMMA, EPSILON_MAX, DECAY_RATE, EPSILON_MIN, log_rewards_dir, learned_policy_dir, use_llm, False, False, llm_model)
        
        # Restore the actual use_attention value
        self.use_attention = use_attention
        self.use_action_toggle = use_action_toggle

        self.action_space_size = action_space_size # Number of actions in the action space
        self.Q_table = np.zeros((*self.num_states, self.action_space_size)) # Initialize Q-table

        # Initialise LLM predictor if needed
        if self.use_llm:
            from LLM_InformationPredictor import InformationPredictor  # lazy
            self.info_predictor = InformationPredictor(model=llm_model)
            self.llm_call_times = []
            self.total_llm_calls = 0
            self.total_llm_time = 0
        
        # Initialise attention space mechanism if needed
        if self.use_attention:
            self.attention_space = AttentionSpace(self.env, self.action_space_size) # instantiate attention space
            self.input_received = False
            self.episode_exploit_mode = False  # Flag to indicate if the agent is in exploit mode for the current episode
            self.global_epsilon_exploit = False  # Flag to indicate if the agent is in exploit mode for the entire training
        
        if self.use_action_toggle:
            self.action_toggle = ActionToggleMechanism(self.env, self.action_space_size)
            self.input_received = False

        # PATH-1: with a hazard-config pool, all grounded signals are rebuilt
        # PER EPISODE at the trigger (no run-level latch), and the policy-shaping
        # prior becomes an EPISODE-SCOPED selection-time bias (Q never mutated).
        self.episode_signal_pool = getattr(env.sar_robot, 'hazard_config_pool', None) is not None
        self.signals_built_this_episode = False
        if self.use_attention:
            self.prior_bias = PriorBiasMechanism(self.env)

        # NEW: Track collection attempts by decision type
        self.collection_by_strategy = {
            'random_exploration': {'correct': 0, 'total': 0},
            'llm_suggestion': {'correct': 0, 'total': 0},
            'learned_policy': {'correct': 0, 'total': 0}
        }
    
    def _standard_epsilon_greedy_policy(self, state, option, worker, valid_actions=None):
        """Standard epsilon-greedy policy with optional LLM predictor call -- for hierarhchical agents"""
        if valid_actions is not None:
            # Select action with epsilon-greedy policy on valid actions only
            if np.random.rand() < self.EPSILON:
                worker.exploration_count += 1
                return np.random.choice(valid_actions)  # Explore with valid actions only
            else:
                worker.exploitation_count += 1
                q_values = [worker.Q_table[state][a] for a in valid_actions]
                return valid_actions[np.argmax(q_values)]  # Exploit best valid action
        
        else:
            if np.random.rand() < self.EPSILON:
                worker.exploration_count += 1
                # when option 1 and I am at location (here we keep track of exploration actions during info collection attempts)
                if option == RobotOption.INFORMATION_COLLECTION.value:
                    # We're in information collection, exploring, and at an info location
                    current_pos = tuple([state[0], state[1]])
                    if current_pos in self.predictor_stats:
                        self.predictor_stats[current_pos]['calls'] += 1
                    
                    ### Case where LLM predictor is ON -----------
                    # Use LLM to predict action if enabled
                    if self.use_llm:
                        start_time = time.time()  # Start timing the LLM call
                        predicted_action, is_correct = self.info_predictor.predict(state, self.env) # Get the prediction from the LLM
                        end_time = time.time()  # End timing the LLM call

                        # Record timing
                        elapsed_time = end_time - start_time
                        self.llm_call_times.append(elapsed_time)
                        self.total_llm_calls += 1
                        self.total_llm_time += elapsed_time

                        if predicted_action != 'NONE':
                            action_index = self.env.sar_robot.info_system.get_collection_action_index(
                                predicted_action, hierarchical=True)
                            if action_index is not None:
                                # Update success statistics
                                if is_correct and current_pos in self.predictor_stats:
                                    self.predictor_stats[current_pos]['successes'] += 1

                                # NEW: Tag this as LLM suggestion
                                self._tag_collection_strategy(state, action_index, 'llm_suggestion')
                        
                                
                                # Record the attempt in memory
                                if predicted_action.startswith("COLLECT_") and not getattr(
                                        self.info_predictor, "feedback_only", False):
                                    # Historical predictor only. The telemetry advisor
                                    # receives feedback AFTER the executed env.step.
                                    info_type = predicted_action.replace("COLLECT_", "")
                                    self.info_predictor.record_attempt(current_pos, info_type, is_correct)
                                return action_index
                    ### Case where LLM predictor is ON -----------

                    # Default random exploration for info location
                    selected_action = np.random.randint(worker.action_space_size)  # Explore - choose randomly
                    action_name = _get_action_name(option, selected_action)
                    # Check if selection is correct
                    is_correct = False
                    info_locations = self.env.sar_robot.info_system.info_locations
                    for location in info_locations:
                        if (current_pos == tuple(location.position) and 
                            state[2] == location.collection_order and 
                            action_name == f'COLLECT_{location.info_type}'):
                            is_correct = True
                            break
                    if is_correct and current_pos in self.predictor_stats:
                        self.predictor_stats[current_pos]['successes'] += 1

                    # NEW: Tag this as random exploration
                    self._tag_collection_strategy(state, selected_action, 'random_exploration')
            
                    return selected_action
                return np.random.randint(worker.action_space_size)  # Explore for other options
            else:
                worker.exploitation_count += 1
                # return np.argmax(worker.Q_table[state])  # Exploit

                action = np.argmax(worker.Q_table[state])
                # NEW: Tag exploitation attempts at info locations
                if option == RobotOption.INFORMATION_COLLECTION.value:
                    self._tag_collection_strategy(state, action, 'learned_policy')
                return action
    
    def _tag_collection_strategy(self, state, action, strategy_type):
        """
        Tag a collection action with its decision strategy for later tracking.
        
        Args:
            state: Current state [row, col, collected, saved]
            action: Action index taken
            strategy_type: 'random_exploration', 'llm_suggestion', or 'learned_policy'
        """
        # Store the tag so we can check it after the action executes
        # We'll use a temporary variable that gets checked in the training loop
        self.last_collection_strategy = strategy_type
        self.last_collection_state = state
        self.last_collection_action = action
            
    

    def _nav_bias_vec(self, state, option, worker):
        """Episode-scoped prior bias B(s,a) for the navigation worker
        (PATH-1 policy shaping). Zeros whenever inactive."""
        if (self.use_attention and self.episode_signal_pool
                and getattr(self, 'prior_bias', None) is not None
                and self.prior_bias.active
                and option == RobotOption.NAVIGATION.value
                and self.env.sar_robot.visited_information_state):
            return self.prior_bias.bias_vector(state, worker.action_space_size)
        return np.zeros(worker.action_space_size)

    def _epsilon_greedy_policy(self, state, option, worker): #  Epsilon-greedy policy used by the hierachical agents
        """
        Epsilon-greedy policy with optional enhancements:
        - LLM prediction for information collection
        - Attention-based exploitation
        - Action toggle for navigation
        """
        # Action toggle for navigation worker
        if self.use_action_toggle and option == RobotOption.NAVIGATION.value and self.env.sar_robot.visited_information_state:
            # Get valid actions from the toggle mechanism
            valid_actions = self.action_toggle.get_valid_actions(state, option)
            if self.episode_signal_pool and self.use_attention:
                # Combined +G: mask + episode-scoped prior at selection time
                bias = self._nav_bias_vec(state, option, worker)
                if np.random.rand() < self.EPSILON:
                    worker.exploration_count += 1
                    return np.random.choice(valid_actions)
                worker.exploitation_count += 1
                q_values = [worker.Q_table[state][a] + bias[a] for a in valid_actions]
                return valid_actions[int(np.argmax(q_values))]
            return self._standard_epsilon_greedy_policy(state, option, worker, valid_actions)

        # Attention mechanism
        elif self.use_attention:
            if self.global_epsilon_exploit:
                if not self.env.sar_robot.visited_information_state:
                    return self._standard_epsilon_greedy_policy(state, option, worker)
                else:
                    worker.exploitation_count += 1
                    return int(np.argmax(worker.Q_table[state] + self._nav_bias_vec(state, option, worker)))  # Exploit (Q + episode prior)
            else:
                if not self.episode_exploit_mode:
                    return self._standard_epsilon_greedy_policy(state, option, worker)
                else:
                    worker.exploitation_count += 1
                    return int(np.argmax(worker.Q_table[state] + self._nav_bias_vec(state, option, worker)))
                
        # Standard epsilon-greedy with optional LLM for information collection
        else:
            return self._standard_epsilon_greedy_policy(state, option, worker)
    

    def _update_attention(self, manager, workers, sensor_readings): # Update attention space for all workers
        if not self.use_attention:
            return

        changed_states = self.attention_space._identify_changed_states(sensor_readings)
        if changed_states:
            for state in changed_states:
                if list((state[0], state[1])) != self.env.sar_robot.target_pos:
                    workers[0].attention_space._update_attention_space(state, sensor_readings)
                else:
                    workers[2].attention_space._update_attention_space(state, sensor_readings)
        workers[0].attention_space._apply_attention_to_q_table(workers[0].Q_table)
        workers[2].attention_space._apply_attention_to_q_table(workers[2].Q_table)
    
    def _update(self, state, action, reward, next_state): 
        # Q-learning update
        best_next_action = np.argmax(self.Q_table[next_state])
        td_target = reward + self.GAMMA * self.Q_table[next_state][best_next_action]
        td_error = td_target - self.Q_table[state][action]
        self.Q_table[state][action] += self.ALPHA * td_error
        
    def _do_hierarchical_q_learning(self, state, manager, workers):
        option = self.env.sar_robot.current_option  # Get current option
        worker = workers[option]  # Get worker for current option
        action = self._epsilon_greedy_policy(state, option, worker)  # Choose action based on epsilon-greedy policy
        # Execute the action in the environment
        obs_, reward, terminated, _, info = self.env.step(action)
        next_state = self._get_state(obs_)

        if self.use_llm:
            # The telemetry predictor learns only from actually executed steps.
            self.info_predictor.record_step(state, action, next_state, reward, option)
            if (getattr(self.info_predictor, "feedback_only", False)
                    and option == RobotOption.INFORMATION_COLLECTION.value
                    and getattr(self, "last_collection_strategy", None) == "llm_suggestion"
                    and int(next_state[2]) > int(state[2])):
                pos = (int(state[0]), int(state[1]))
                if pos in self.predictor_stats:
                    self.predictor_stats[pos]["successes"] += 1
        
        if self.use_action_toggle and option == RobotOption.NAVIGATION.value and self.env.sar_robot.visited_information_state:
            # Get valid actions for next state
            valid_next_actions = self.action_toggle.get_valid_actions(next_state, option)

            # Calculate best valid next action
            next_q_values = [worker.Q_table[next_state][a] for a in valid_next_actions]
            best_next_action = valid_next_actions[np.argmax(next_q_values)]
            
            # Calculate TD target using only valid actions
            td_target = reward + worker.GAMMA * worker.Q_table[next_state][best_next_action]
            td_error = td_target - worker.Q_table[state][action]
            worker.Q_table[state][action] += worker.ALPHA * td_error
        else:
            # Use regular Q-learning update for other options
            worker._update(state, action, reward, next_state)
        
        # Update manager Q-table (no need to filter here as manager selects options, not actions)
        manager._update(state, option, reward, next_state)

        return next_state, reward, terminated, info, {
            "option": option, 
            "option_name": RobotOption(option).name, 
            "action": action, 
            "action_name": _get_action_name(option, action)
        }


    def train(self, manager, workers, num_episodes):
        total_rewards_per_episode = np.zeros(num_episodes)
        total_steps_per_episode = np.zeros(num_episodes)
        Rewards = 0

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

            # PATH-1: retract episode-scoped signals at reset
            self.signals_built_this_episode = False
            if self.use_attention and self.episode_signal_pool:
                self.prior_bias.clear()

            if episode % 100 == 0:
                print(f"Episode: {episode} | Reward: {Rewards} | epsilon: {self.EPSILON}")

            if self.use_llm:
                # Reset episode-specific trajectory at the start of each episode
                self.info_predictor.reset_episode()

            # Save Q-tables periodically
            if self.learned_policy_dir and episode > 0 and episode % self.save_interval == 0:
                self.save_learned_policy(episode, manager, workers)

            obs, _ = self.env.reset(seed=episode)
            s = self._get_state(obs)
            terminated = False
            Rewards, steps_cnt, episode_return_Q = 0, 0, 0

            # Episode-specific tracking
            episode_mission_completed = False
            episode_info_collected = False
            while not terminated:
                if self.env.sar_robot.visited_information_state:

                    if self.episode_signal_pool:
                        # PATH-1: rebuild signals from THIS episode's grounded
                        # report, exactly once per episode at the trigger.
                        if not self.signals_built_this_episode:
                            if self.use_action_toggle:
                                self.action_toggle.update_from_sensor_readings(self.env.sar_robot.sensor_readings)
                            if self.use_attention:
                                self.prior_bias.build(self.env.sar_robot.hazards, self.env.sar_robot.poi)
                            self.signals_built_this_episode = True
                    else:
                        # Legacy single-report behaviour (unchanged)
                        if self.use_action_toggle and not self.input_received:
                            self.action_toggle.update_from_sensor_readings(self.env.sar_robot.sensor_readings)
                            self.input_received = True
                            print(f"Updated action toggle mechanism at episode {episode}")
                        if self.use_attention and not self.input_received:
                            self._update_attention(manager, workers, self.env.sar_robot.sensor_readings)
                            self.input_received = True
                            print(f"Updated attention space with new information at episode {episode}")
                    
                    # Set exploit mode for attention
                    if self.use_attention and not self.global_epsilon_exploit:
                        self.episode_exploit_mode = True

                s_, r, terminated, info, step_info = self._do_hierarchical_q_learning(s, manager, workers)  # Execute hierarchical Q-learning step

                # NEW: Check if this was a collection action and track its outcome
                if hasattr(self, 'last_collection_strategy'):
                    if r > 0 and step_info['option'] == RobotOption.INFORMATION_COLLECTION.value:
                        # Successful collection
                        strategy = self.last_collection_strategy
                        self.collection_by_strategy[strategy]['correct'] += 1
                        self.collection_by_strategy[strategy]['total'] += 1
                    elif step_info['option'] == RobotOption.INFORMATION_COLLECTION.value:
                        # Failed collection attempt
                        strategy = self.last_collection_strategy
                        self.collection_by_strategy[strategy]['total'] += 1
                    
                    # Clear the tag
                    delattr(self, 'last_collection_strategy')
                ## new 

                Rewards += r
                # print(f'state: {s} | option: {step_info["option"]} - {step_info["option_name"]} | action: {step_info["action"]} - {step_info["action_name"]} | reward: {r} | next state: {s_} | done: {terminated}')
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

            if self.log_rewards_dir:
                with self.writer.as_default():
                    tf.summary.scalar('Episode Return', Rewards, step=episode)
                    tf.summary.scalar('Steps per Episode', steps_cnt, step=episode)
                    if episode_mission_completed:
                        tf.summary.scalar('Collisions in Successful Episode', self.env.sar_robot.episode_collisions, step=episode)
            
            if self.use_attention and self.global_epsilon_exploit: 
                manager.EPSILON = self._decay_epsilon(num_episodes) if not self.env.sar_robot.visited_information_state else self._decay_epsilon_exploit()
                for w in workers.values():
                    w._decay_epsilon(num_episodes) if not self.env.sar_robot.visited_information_state else w._decay_epsilon_exploit()
            else:
                manager.EPSILON = self._decay_epsilon(num_episodes)
                for w in workers.values():
                    w._decay_epsilon(num_episodes)

            total_rewards_per_episode[episode] = Rewards
            total_steps_per_episode[episode] = steps_cnt

        # Save final Q-table
        if self.learned_policy_dir:
            self.save_learned_policy(num_episodes, manager, workers)
        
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
        total_query_attempts = self.env.sar_robot.info_system.get_total_query_attempts()  # NEW
            
        # Compute total exploration/exploitation across all workers
        total_exploration = 0
        total_exploitation = 0
        worker_stats = {}
        
        for worker_id, worker in workers.items():
            total_exploration += worker.exploration_count
            total_exploitation += worker.exploitation_count
            
            worker_total_actions = (
                worker.exploitation_count + worker.exploration_count
            )
            worker_stats[worker_id] = {
                'exploration_count': worker.exploration_count,
                'exploitation_count': worker.exploitation_count,
                # A worker can legitimately be unused in a finite run.
                # Define its exploration fraction as 0 rather than crashing.
                'exploration_ratio': (
                    worker.exploration_count / worker_total_actions
                    if worker_total_actions > 0 else 0.0
                )
            }

        # Calculate exploration-specific collection success rate statistics -- new
        total_exploration_calls = sum(stats['calls'] for stats in self.predictor_stats.values())
        total_exploration_successes = sum(stats['successes'] for stats in self.predictor_stats.values())
        exploration_success_rate = (total_exploration_successes / max(1, total_exploration_calls)) * 100
        
        # Store metrics in dictionary for return
        metrics = {
            'total_exploration_actions': total_exploration,
            'total_exploitation_actions': total_exploitation,
            'exploration_exploitation_ratio': (
                total_exploration / (total_exploration + total_exploitation)
                if (total_exploration + total_exploitation) > 0 else 0.0
            ),
            'average_reward_per_episode': np.mean(total_rewards_per_episode),
            'average_steps_per_episode': np.mean(total_steps_per_episode),
            'best_episode_reward': np.max(total_rewards_per_episode),
            'worst_episode_reward': np.min(total_rewards_per_episode),
            'mission_success_rate': mission_success_rate,
            'info_collection_success_rate': info_collection_success_rate,
            'collection_success_rate': collection_success_rate,
            'collection_stats': collection_stats,
            'total_query_attempts': total_query_attempts,  # NEW
            'average_query_attempts_per_episode': total_query_attempts / num_episodes,  # NEW
            'worker_stats': worker_stats,
            'total_hazard_collisions_in_successful_episodes': successful_episode_collisions, ## -- new
            'successful_episodes_with_collisions': successful_episodes_with_collisions, ## -- new
            'collision_rate_in_successful_episodes': collision_rate_successful, ## -- new
            'average_collisions_per_successful_episode': avg_collisions_per_success, ## -- new
            'collision_counts_per_successful_episode': collision_counts_successful, ## -- new
            'mission_success_no_collisions_rate': mission_success_no_collisions_rate, ## -- new
            'hierarchical': True, 
            'llm_active': self.use_llm, 
            'attention_active': self.use_attention,
            'action_toggle_active': self.use_action_toggle,
            'predictor_stats': {
                'total_calls': total_exploration_calls,
                'total_successes': total_exploration_successes,
                'overall_success_rate': exploration_success_rate,
                'by_location': self.predictor_stats
            }
        }

        # Calculate separate success rates by strategy
        strategy_stats = {}
        for strategy, counts in self.collection_by_strategy.items():
            if counts['total'] > 0:
                success_rate = (counts['correct'] / counts['total']) * 100
                strategy_stats[strategy] = {
                    'correct': counts['correct'],
                    'total': counts['total'],
                    'success_rate': success_rate
                }
            else:
                strategy_stats[strategy] = {
                    'correct': 0,
                    'total': 0,
                    'success_rate': 0.0
                }

        # Add to metrics dictionary
        metrics['collection_by_strategy'] = strategy_stats

        # Add LLM-specific metrics if enabled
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

        # Print final statistics
        self._print_training_statistics(metrics, successful_episodes, workers)

        return total_rewards_per_episode, total_steps_per_episode, metrics, workers
    

    def _print_training_statistics(self, metrics, successful_episodes, workers):
        # Print final statistics
        print("\nTraining Complete!")

        print("\nExploration and Exploitation Statistics per Worker:")
        for worker_id, worker in workers.items():
            print(f"\nWorker {worker_id}:")
            print(f"Exploration actions: {worker.exploration_count}")
            print(f"Exploitation actions: {worker.exploitation_count}")
            worker_total_actions = (
                worker.exploitation_count + worker.exploration_count
            )
            worker_exploration_ratio = (
                worker.exploration_count / worker_total_actions
                if worker_total_actions > 0 else 0.0
            )
            print(
                f"Exploration/exploitation ratio: "
                f"{worker_exploration_ratio:.2f}"
            )
            
        print("\nCombined Statistics:")
        print(f"Total exploration actions across all workers: {metrics['total_exploration_actions']}")
        print(f"Total exploitation actions across all workers: {metrics['total_exploitation_actions']}")
        print(f"Overall exploration/exploitation ratio: {metrics['exploration_exploitation_ratio']:.2f}")

        print("\nInformation Collection Statistics:")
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
        
        # NEW: Print collection strategy breakdown
        print("\nCollection Success by Decision Strategy:")
        print(f"\nRandom Exploration (ε-greedy):")
        print(f"  Attempts: {metrics['collection_by_strategy']['random_exploration']['total']}")
        print(f"  Correct: {metrics['collection_by_strategy']['random_exploration']['correct']}")
        print(f"  Success Rate: {metrics['collection_by_strategy']['random_exploration']['success_rate']:.1f}%")
        
        if self.use_llm:
            print(f"\nLLM Suggestions:")
            print(f"  Attempts: {metrics['collection_by_strategy']['llm_suggestion']['total']}")
            print(f"  Correct: {metrics['collection_by_strategy']['llm_suggestion']['correct']}")
            print(f"  Success Rate: {metrics['collection_by_strategy']['llm_suggestion']['success_rate']:.1f}%")
        
        print(f"\nLearned Policy (Q-table exploitation):")
        print(f"  Attempts: {metrics['collection_by_strategy']['learned_policy']['total']}")
        print(f"  Correct: {metrics['collection_by_strategy']['learned_policy']['correct']}")
        print(f"  Success Rate: {metrics['collection_by_strategy']['learned_policy']['success_rate']:.1f}%")
        
        # Overall weighted average
        total_attempts = sum(s['total'] for s in metrics['collection_by_strategy'].values())
        total_correct = sum(s['correct'] for s in metrics['collection_by_strategy'].values())
        overall_rate = (total_correct / total_attempts * 100) if total_attempts > 0 else 0
        print(f"\nOverall Collection Success Rate: {overall_rate:.1f}%")
        print(f"  (Weighted average of all strategies)")

### THIS IS THE MAIN HIERARCHICAL AGENT ------------------------------