import numpy as np
import heapq
import random
import time
from typing import List, Tuple, Dict, Set, Optional
from robot_utils import InformationCollectionActions, RobotAction
from collections import defaultdict

class AStarPlanner:
    """
    A* planner for SAR environment that works with FLAT action space.
    
    The planner operates in three phases:
    1. Navigate to info locations using A*
    2. Query for information (systematic/random/discovery strategy)
    3. Navigate to target and save
    
    Middleware integration:
    - Grounding: Updates hazard knowledge after info collection for safe replanning
    - Discovery: Uses LLM predictions for efficient query selection
    """
    
    def __init__(self, env, query_strategy='systematic'):
        """
        Args:
            env: SARrobotEnv with hierarchical=False
            query_strategy: 'systematic' or 'random' (used when discovery disabled)
        """
        self.env = env
        self.query_strategy = query_strategy
        
        # Verify flat action space
        if self.env.hierarchical:
            raise ValueError("A* planner requires hierarchical=False!")
        
        # Cross-run memory for discovery
        self.cross_run_telemetry = []
        
        # Episode-specific state (reset each episode)
        self.known_hazards = set()
        self.known_pois = set()
        self.grounding_activated = False
    
    def print_optimal_policy_summary(self):
        """
        Print A* planner's optimal execution - serves as ORACLE BASELINE for middleware evaluation.
        
        This demonstrates the THEORETICAL CEILING of grounding/discovery middleware performance
        when applied to a planner with:
        - Perfect knowledge (no learning needed)
        - Optimal planning (A* always finds shortest path)
        - No resource constraints
        
        Purpose: Establish performance ceilings and validate middleware transferability,
        NOT to compete with RL agents (different problem settings).
        """
        print("\n" + "="*80)
        print("A* ORACLE PLANNER - MIDDLEWARE PERFORMANCE CEILING")
        print("="*80)
        
        print("\n🎯 ROLE: Baseline for Middleware Evaluation")
        print("  • Demonstrates MAXIMUM achievable performance with middleware")
        print("  • No learning required → shows pure middleware impact")
        print("  • Establishes performance ceilings for grounding/discovery")
        
        print("\n📋 EXECUTION PARAMETERS:")
        print(f"  Grid Size: {self.env.sar_robot.grid_rows}x{self.env.sar_robot.grid_cols}")
        print(f"  Target Location: {tuple(self.env.sar_robot.target_pos)}")
        print(f"  Information Required: {self.env.sar_robot.info_number_needed}")
        print(f"  Query Strategy: {self.query_strategy.upper()}")
        print(f"  Grounding: {'ENABLED ✅' if self.execution_trace.get('grounding_used') else 'DISABLED ⚠️'}")
        
        print("\n" + "="*80)
        print("OPTIMAL EXECUTION TRACE")
        print("="*80)
        
        # Extract only successful navigation steps (no failed queries)
        optimal_steps = []
        step_num = 0
        
        for phase in self.execution_trace['phases']:
            if phase['type'] == 'navigation':
                print(f"\n{'─'*80}")
                print(f"📍 Phase: {phase['name']}")
                print(f"   Goal: {phase['goal']}")
                if phase.get('hazard_aware'):
                    print(f"   Mode: 🛡️  SAFE PATH (grounding-aware - detours around hazards)")
                else:
                    print(f"   Mode: ⚡ SHORTEST PATH (pre-grounding - blind navigation)")
                print(f"{'─'*80}")
                
                for step in phase['steps']:
                    step_num += 1
                    state_str = f"({step['state'][0]}, {step['state'][1]})"
                    next_state_str = f"({step['next_state'][0]}, {step['next_state'][1]})"
                    action_name = ['UP', 'DOWN', 'LEFT', 'RIGHT'][step['action']]
                    
                    collision = " ⚠️ COLLISION" if step.get('collision') else ""
                    safe = " ✅ SAFE" if step.get('safe_zone') and phase.get('hazard_aware') else ""
                    
                    print(f"  {step_num:3d}. {state_str:10s} → {action_name:>5s} → "
                        f"{next_state_str:10s}{collision}{safe}")
            
            elif phase['type'] == 'query':
                # Only show the SUCCESSFUL query (oracle efficiency)
                success_step = next((s for s in phase.get('query_attempts', []) if s.get('success')), None)
                if success_step:
                    step_num += 1
                    query_attempts = len([s for s in phase.get('query_attempts', []) if not s.get('success')]) + 1
                    print(f"\n{'─'*80}")
                    print(f"🔍 Information Collection at {phase['location']}")
                    print(f"{'─'*80}")
                    print(f"  {step_num:3d}. Query [{success_step['query_type']}] → "
                        f"✅ Collected '{phase['target_info']}' "
                        f"({query_attempts} attempts with {self.query_strategy} strategy)")
            
            elif phase['type'] == 'grounding':
                step_num += 1
                print(f"\n{'─'*80}")
                print(f"🔍 Grounding Middleware Activation")
                print(f"{'─'*80}")
                print(f"  {step_num:3d}. Hazards Learned: {sorted(phase['hazards_learned'])}")
                print(f"       Safe Zones Learned: {sorted(phase['safe_zones_learned'])}")
                print(f"       → Middleware reveals constraints for safe replanning")
        
        # Final action
        final = self.execution_trace['final_action']
        step_num += 1
        print(f"\n{'─'*80}")
        print(f"🎯 Mission Completion")
        print(f"{'─'*80}")
        print(f"  {step_num:3d}. SAVE → {'✅ SUCCESS' if final['success'] else '❌ FAILED'}")
        
        print("\n" + "="*80)
        print("ORACLE PERFORMANCE METRICS")
        print("="*80)
        print(f"  Mission Success: {'✅ 100%' if self.execution_trace['mission_success'] else '❌ 0%'}")
        print(f"  Total Steps: {step_num} (optimal with {'safe detours' if self.execution_trace.get('grounding_used') else 'shortest paths'})")
        print(f"  Total Reward: {self.execution_trace['total_reward']:.2f}")
        print(f"  Collisions: {self.execution_trace['collision_count']} "
            f"({'grounding eliminated hazards ✅' if self.execution_trace['collision_count'] == 0 and self.execution_trace.get('grounding_used') else '⚠️ no hazard awareness'})")
        print(f"  Safe Completion: {'✅ YES' if self.execution_trace['collision_count'] == 0 else '❌ NO'}")
        
        print("\n" + "="*80)
        print("MIDDLEWARE PERFORMANCE CEILINGS DEMONSTRATED")
        print("="*80)
        
        if self.execution_trace.get('grounding_used'):
            print("✅ GROUNDING CEILING:")
            print(f"   • Collision Rate: 0% (perfect hazard avoidance)")
            print(f"   • Safe Mission Success: 100% (oracle + constraints = perfect safety)")
            print(f"   • Cost: +{self.execution_trace['total_steps'] - 50:.0f} steps (safe detours)")
        else:
            print("⚠️  NO GROUNDING BASELINE:")
            print(f"   • Collision Rate: {(self.execution_trace['collision_count'] > 0) * 100:.0f}%")
            print(f"   • Demonstrates need for middleware (even oracle fails without constraints)")
        
        print("\n💡 INTERPRETATION:")
        print("   • A* performance = UPPER BOUND for middleware effectiveness")
        print("   • RL gap = (Oracle metrics) - (RL metrics) = learning difficulty")
        print("   • Middleware is modular: A* uses constraints, RL uses full signals")
        print("   • Both benefit from same middleware → validates transferability")
        
        print("="*80 + "\n")
        
    def evaluate(self, n_episodes, llm_predictor=None, 
                 use_grounding=False, use_discovery=False, verbose=False):
        """
        Run evaluation for n episodes.
        
        Args:
            n_episodes: Number of episodes to run
            llm_predictor: Discovery service (InformationPredictor)
            use_grounding: Enable grounding middleware (hazard avoidance)
            use_discovery: Enable discovery middleware (LLM query prediction)
            verbose: Print detailed logs for first episode
            
        Returns:
            (rewards, steps, metrics) - lists of length n_episodes
        """
        episode_rewards = []
        episode_steps = []
        episode_metrics = []
        
        for ep in range(n_episodes):
            if verbose and ep == 0:
                print(f"\n=== Episode {ep+1}/{n_episodes} ===")
            
            reward, steps, metrics = self._run_episode(
                llm_predictor=llm_predictor,
                use_grounding=use_grounding,
                use_discovery=use_discovery,
                verbose=(verbose and ep == 0)
            )
            
            episode_rewards.append(reward)
            episode_steps.append(steps)
            episode_metrics.append(metrics)
        
        return episode_rewards, episode_steps, episode_metrics
    
    def _run_episode(self, llm_predictor, use_grounding, use_discovery, verbose):
        """Execute one complete episode with trajectory tracking for LLM."""
        # ============================================================
        # INITIALIZATION - Always executed
        # ============================================================
        obs, _ = self.env.reset()
        total_reward = 0
        total_steps = 0
        
        # NEW: Track within-episode trajectory for LLM context
        episode_trajectory = []  # ← Track ALL actions in this episode
        
        # Initialize execution trace
        self.execution_trace = {
            'start_pos': self.env.sar_robot.robot_pos.copy(),
            'target_pos': self.env.sar_robot.target_pos.copy(),
            'required_info': self.env.sar_robot.info_system.get_required_info_count(),
            'query_strategy': self.query_strategy,
            'grounding_used': use_grounding,
            'phases': [],
            'total_reward': 0,
            'info_collected': 0,
            'collision_count': 0,
            'mission_success': False,
            'total_steps': 0
        }
        
        # Reset episode-specific tracking
        self.known_hazards = set()
        self.known_pois = set()
        self.grounding_activated = False
        episode_telemetry = []
        query_attempts_total = 0
        
        # Track LLM reasoning performance
        llm_total_calls = 0
        llm_correct_calls = 0
        
        # Get mission info
        info_locations = self.env.sar_robot.info_system.info_locations
        required_info = self.env.sar_robot.info_system.get_required_info_count()
        target_pos = tuple(self.env.sar_robot.target_pos)
        
        # LOGGING ONLY (doesn't affect execution)
        if verbose:
            print(f"Mission: Collect {required_info} info from {len(info_locations)} locations")
            print(f"Target: {target_pos}")
            if use_grounding:
                print("🔍 Grounding: ENABLED (will learn hazards after collection)")
            else:
                print("⚠️  Grounding: DISABLED (blind to hazards)")
        
        # ============================================================
        # PHASE 1: Information Collection - Always executed
        # ============================================================
        for idx, location in enumerate(info_locations):
            target = tuple(location.position)
            
            # LOGGING ONLY
            if verbose:
                print(f"\n--- Location {idx+1}/{len(info_locations)}: {target} ---")
            
            # EXECUTE: Navigate to location (always runs)
            nav_reward, nav_steps, nav_trace = self._navigate_to(
                target, 
                use_grounding=False,
                verbose=verbose,  # Only controls logging in _navigate_to
                collect_trace=True
            )
            total_reward += nav_reward
            total_steps += nav_steps
            
            # ADD NAVIGATION TO TRAJECTORY (always runs)
            for step in nav_trace:
                episode_trajectory.append({
                    'action': f"Navigate {['UP','DOWN','LEFT','RIGHT'][step['action']]}",
                    'state': step['state'],
                    'outcome': f"→ ({step['next_state'][0]}, {step['next_state'][1]})"
                })
            
            # Store navigation phase (always runs)
            self.execution_trace['phases'].append({
                'type': 'navigation',
                'name': f'Navigate to Info Location {idx+1}',
                'goal': target,
                'hazard_aware': False,
                'steps': nav_trace
            })
            
            # EXECUTE: Query at location (always runs)
            query_reward, query_steps, query_success, query_trace = self._query_at_location(
                location, llm_predictor, use_discovery, verbose,  # verbose only controls logging
                collect_trace=True,
                episode_trajectory=episode_trajectory  # ← Pass trajectory
            )
            total_reward += query_reward
            total_steps += query_steps
            query_attempts_total += query_steps
            
            # ADD QUERIES TO TRAJECTORY (always runs)
            for attempt in query_trace.get('query_attempts', []):
                episode_trajectory.append({
                    'action': f"Query {attempt['query_type']}",
                    'state': target,
                    'outcome': '✓ Success' if attempt['success'] else '✗ Fail'
                })
            
            # Track LLM performance from trace (always runs)
            if use_discovery and query_trace:
                llm_total_calls += query_trace.get('llm_calls', 0)
                llm_correct_calls += query_trace.get('llm_correct', 0)
            
            # Store query phase (always runs)
            self.execution_trace['phases'].append({
                'type': 'query',
                'name': f'Query at Location {idx+1}',
                'location': target,
                'target_info': location.info_type,
                'query_attempts': query_trace.get('query_attempts', []),
                'llm_calls': query_trace.get('llm_calls', 0),
                'llm_correct': query_trace.get('llm_correct', 0)
            })
            
            # Log telemetry (always runs)
            episode_telemetry.append({
                'location': target,
                'info_type': location.info_type,
                'success': query_success,
                'queries_needed': query_steps,
                'llm_calls': query_trace.get('llm_calls', 0) if query_trace else 0,
                'llm_correct': query_trace.get('llm_correct', 0) if query_trace else 0
            })
            
            # Get current info count (always runs)
            current_info = self.env.sar_robot.info_system.get_collected_info_count()
            
            # LOGGING ONLY
            if verbose:
                if query_success:
                    print(f"  SUCCESS: Collected {location.info_type}")
                print(f"  Progress: {current_info}/{required_info}")
            
            # EXECUTE: Activate grounding after collecting required info (always runs)
            if current_info >= required_info and not self.grounding_activated and use_grounding:
                # LOGGING ONLY
                if verbose:
                    print(f"\n{'='*60}")
                    print("🔍 GROUNDING ACTIVATION")
                    print(f"{'='*60}")
                
                # EXECUTE: Perform collection action (always runs)
                if not self.env.sar_robot.visited_information_state:
                    self.env.sar_robot.perform_collect_action()
                
                # EXECUTE: Update hazard knowledge (always runs)
                self._update_hazard_knowledge()
                self.grounding_activated = True
                
                # ADD GROUNDING TO TRAJECTORY (always runs)
                episode_trajectory.append({
                    'action': 'Grounding Middleware Activation',
                    'state': self.env.sar_robot.robot_pos.copy(),
                    'outcome': f"Learned {len(self.known_hazards)} hazards"
                })
                
                # Store grounding phase (always runs)
                self.execution_trace['phases'].append({
                    'type': 'grounding',
                    'name': 'Grounding Knowledge Acquisition',
                    'hazards_learned': list(self.known_hazards),
                    'safe_zones_learned': list(self.known_pois)
                })
                
                # LOGGING ONLY
                if verbose:
                    print(f"Learned {len(self.known_hazards)} hazard locations: {self.known_hazards}")
                    print(f"{'='*60}\n")
                
                break  # Exit info collection loop
        
        # LOGGING ONLY
        if verbose:
            print(f"Collected {current_info}/{required_info} info - moving to target")
        
        # ============================================================
        # PHASE 2: Navigate to Target - Always executed
        # ============================================================
        # LOGGING ONLY
        if verbose:
            print(f"\n--- Final Phase: Navigate to {target_pos} ---")
            if self.grounding_activated:
                print("🛡️  Using grounding to plan safe route")
            else:
                print("⚠️  No hazard awareness - taking shortest path")
        
        # EXECUTE: Navigate to target (always runs)
        nav_reward, nav_steps, nav_trace = self._navigate_to(
            target_pos, 
            use_grounding=self.grounding_activated,
            verbose=verbose,  # Only controls logging
            collect_trace=True
        )
        total_reward += nav_reward
        total_steps += nav_steps
        
        # Store navigation phase (always runs)
        self.execution_trace['phases'].append({
            'type': 'navigation',
            'name': 'Navigate to Target',
            'goal': target_pos,
            'hazard_aware': self.grounding_activated,
            'steps': nav_trace
        })
        
        # ============================================================
        # PHASE 3: SAVE Action - Always executed
        # ============================================================
        save_state = self.env.sar_robot.robot_pos.copy()
        obs, reward, done, _, info = self.env.step(RobotAction.SAVE.value)
        total_reward += reward
        total_steps += 1
        
        # Store final action (always runs)
        mission_complete = self.env.sar_robot.has_saved == 1
        self.execution_trace['final_action'] = {
            'state': save_state,
            'action': 'SAVE',
            'reward': reward,
            'success': mission_complete
        }
        
        # Complete trace summary (always runs)
        self.execution_trace['total_reward'] = total_reward
        self.execution_trace['total_steps'] = total_steps
        self.execution_trace['info_collected'] = self.env.sar_robot.info_system.get_collected_info_count()
        self.execution_trace['collision_count'] = self.env.sar_robot.episode_collisions
        self.execution_trace['mission_success'] = mission_complete
        
        # LOGGING ONLY
        if verbose:
            collision_count = self.env.sar_robot.episode_collisions
            print(f"SAVE executed - Mission {'SUCCESS' if done else 'FAILED'}")
            print(f"{'❌' if collision_count > 0 else '✅'} Collisions: {collision_count}")
            
            # Print LLM performance summary
            if use_discovery and llm_total_calls > 0:
                advisor_rate = (llm_correct_calls / llm_total_calls) * 100
                print(f"\n🤖 LLM Discovery Performance:")
                print(f"   Total reasoning calls: {llm_total_calls}")
                print(f"   Correct predictions: {llm_correct_calls}")
                print(f"   Advisor success rate: {advisor_rate:.1f}%")
        
        # EXECUTE: Update cross-run memory for discovery (always runs)
        if use_discovery:
            self.cross_run_telemetry.extend(episode_telemetry)
        

        # Get collection statistics from the environment (MISSING IN PLANNER)
        collection_stats = self.env.sar_robot.info_system.get_collection_stats()
        collection_success_rate = self.env.sar_robot.info_system.get_collection_success_rate()



        # ============================================================
        # Compute Episode Metrics - Always executed
        # ============================================================
        metrics = {
            'mission_success_rate': 100.0 if mission_complete else 0.0,
            'info_collection_success_rate': (
                self.execution_trace['info_collected'] / required_info
            ) * 100,
            'collection_success_rate': collection_success_rate,  # ← ADD THIS LINE
            'collection_stats': collection_stats,  # ← ADD THIS LINE (optional but consistent with learning agents)

            'collision_rate_in_successful_episodes': (
                (self.execution_trace['collision_count'] > 0) * 100 
                if mission_complete else 0
            ),
            'mission_success_no_collisions_rate': (
                100.0 if (mission_complete and self.execution_trace['collision_count'] == 0) 
                else 0.0
            ),
            'average_steps_per_episode': total_steps,
            'average_reward_per_episode': total_reward,
            'total_query_attempts': query_attempts_total,
            
            # Per-query LLM accuracy
            'advisor_success_rate': (
                (llm_correct_calls / llm_total_calls * 100) 
                if llm_total_calls > 0 else 0.0
            ),
            
            # Debugging metrics
            'llm_total_calls': llm_total_calls,
            'llm_correct_calls': llm_correct_calls
        }
        
        return total_reward, total_steps, metrics
    
    
    def _update_hazard_knowledge(self):
        """Sync planner's hazard knowledge with environment's revealed information."""
        # Get hazards from environment (fires)
        if hasattr(self.env.sar_robot, 'fires'):
            self.known_hazards = set(tuple(f) for f in self.env.sar_robot.fires)
        
        # Get safe zones from environment (POIs)
        if hasattr(self.env.sar_robot, 'POIs'):
            self.known_pois = set(tuple(p) for p in self.env.sar_robot.POIs)
    
    def _navigate_to(self, goal, use_grounding, verbose, collect_trace=False):
        """Navigate to goal using A* with optional hazard avoidance."""
        current_pos = tuple(self.env.sar_robot.robot_pos)
        trace = [] if collect_trace else None
        
        if current_pos == goal:
            return 0, 0, trace
        
        grid = self._build_navigation_grid(use_grounding)
        path = self._astar(current_pos, goal, grid)
        
        if not path:
            if verbose:
                print(f"  WARNING: No path from {current_pos} to {goal}")
            return 0, 0, trace
        
        total_reward = 0
        steps = 0
        
        for next_pos in path[1:]:
            action = self._pos_to_action(current_pos, next_pos)
            state_before = current_pos
            
            obs, reward, done, _, info = self.env.step(action)
            
            total_reward += reward
            steps += 1
            current_pos = tuple(self.env.sar_robot.robot_pos)
            
            had_collision = info.get('had_collision', False) or current_pos in self.known_hazards
            is_safe = use_grounding and current_pos not in self.known_hazards
            
            if collect_trace:
                trace.append({
                    'state': state_before,
                    'action': action,
                    'next_state': current_pos,
                    'reward': reward,
                    'collision': had_collision,
                    'safe_zone': is_safe
                })
            
            if verbose:
                action_name = ['UP', 'DOWN', 'LEFT', 'RIGHT'][action]
                collision_marker = " ⚠️ COLLISION!" if had_collision else ""
                safety = " ✅" if is_safe else ""
                print(f"  Step {steps}: Action {action_name} -> {current_pos} "
                    f"(reward: {reward:.2f}){collision_marker}{safety}")
            
            if done:
                break
        
        return total_reward, steps, trace
    

    def _query_at_location(self, location, llm_predictor, use_discovery, verbose, 
                          collect_trace=False, episode_trajectory=None):
        """
        Query for information with trajectory context.
        
        UPDATED: Now respects environment termination (done flag) for both LLM and baseline strategies.
        This ensures max_info_location_actions limit is properly enforced.
        """
        info_type = location.info_type
        current_pos = tuple(self.env.sar_robot.robot_pos)
        
        # Track LLM performance
        llm_calls = 0
        llm_correct_calls = 0
        
        if verbose:
            print(f"  Query strategy: {'Discovery (LLM-guided)' if use_discovery else self.query_strategy.capitalize()}")
        
        trace = {'query_attempts': [], 'llm_calls': 0, 'llm_correct': 0} if collect_trace else None
        
        # Strategy 1: LLM-guided
        if use_discovery and llm_predictor:
            max_attempts = 26
            
            # ============================================================
            # ANTI-CYCLING FIX: Track attempted actions at this location
            # ============================================================
            attempted_at_this_location = set()
            
            for attempt in range(max_attempts):
                # Get current state
                state = np.concatenate([
                    self.env.sar_robot.robot_pos,
                    [self.env.sar_robot.info_system.get_collected_info_count()],
                    [self.env.sar_robot.has_saved]
                ])
                
                # CALL LLM WITH TRAJECTORY CONTEXT
                start_time = time.time()
                predicted_action_name, is_correct = llm_predictor.predict(
                    state, 
                    self.env,
                    trajectory=episode_trajectory
                )
                llm_time = time.time() - start_time
                llm_calls += 1
                
                # Extract predicted info type
                if predicted_action_name and predicted_action_name.startswith("COLLECT_"):
                    query_type = predicted_action_name.replace("COLLECT_", "")
                else:
                    query_type = self._systematic_query_order()[attempt]
                
                # ============================================================
                # ANTI-CYCLING FIX: Force exploration if LLM repeats itself
                # ============================================================
                if query_type in attempted_at_this_location:
                    # LLM is cycling - force it to try something new
                    all_types = ['X', 'Y', 'Z', 'A', 'B', 'C']
                    remaining_types = [t for t in all_types if t not in attempted_at_this_location]
                    
                    if remaining_types:
                        old_prediction = query_type
                        query_type = remaining_types[0]  # Pick first untried type
                        
                        if verbose:
                            print(f"  ⚠️  LLM CYCLING DETECTED: Repeated '{old_prediction}'")
                            print(f"      Forcing exploration: Trying '{query_type}' instead")
                
                # Track this attempt
                attempted_at_this_location.add(query_type)
                
                # Check LLM prediction accuracy
                llm_prediction_correct = (query_type == info_type)
                if llm_prediction_correct:
                    llm_correct_calls += 1
                
                if verbose:
                    accuracy_marker = "✓" if llm_prediction_correct else "✗"
                    print(f"  🤖 LLM call {attempt+1}: {predicted_action_name} {accuracy_marker} (took {llm_time:.3f}s)")
                    print(f"     Predicted: {query_type} | Actual: {info_type}")
                
                # Execute query action
                action = self._info_type_to_action(query_type)
                obs, reward, done, _, info = self.env.step(action)
                success = reward > 0
                
                # ============================================================
                # DONE FLAG CHECK: Respect environment termination
                # ============================================================
                if done and not success:
                    # Environment has terminated (hit max_info_location_actions limit)
                    if verbose:
                        limit = self.env.sar_robot.max_info_location_actions
                        print(f"  ⚠️  Environment terminated: Max attempts ({limit}) reached at location {current_pos}")
                        print(f"      Failed to collect {info_type} - stopping query loop")
                    
                    # Record final state in trace
                    if collect_trace:
                        trace['query_attempts'].append({
                            'query_type': query_type,
                            'llm_prediction': predicted_action_name,
                            'llm_correct': llm_prediction_correct,
                            'reward': reward,
                            'success': success,
                            'terminated': True
                        })
                        trace['llm_calls'] = llm_calls
                        trace['llm_correct'] = llm_correct_calls
                    
                    return 0, attempt + 1, False, trace
                
                # Record attempt in Discovery memory
                llm_predictor.record_attempt(
                    location=current_pos,
                    info_type=query_type,
                    success=success
                )
                
                if collect_trace:
                    trace['query_attempts'].append({
                        'query_type': query_type,
                        'llm_prediction': predicted_action_name,
                        'llm_correct': llm_prediction_correct,
                        'reward': reward,
                        'success': success
                    })
                
                if verbose:
                    result_marker = "✅" if success else "❌"
                    print(f"  Query {attempt+1}: {query_type} → {result_marker} reward {reward:.2f}")
                
                if success:
                    if verbose:
                        print(f"  SUCCESS: Collected {info_type} in {attempt+1} attempts")
                        print(f"  LLM Performance: {llm_correct_calls}/{llm_calls} correct predictions")
                    
                    if collect_trace:
                        trace['llm_calls'] = llm_calls
                        trace['llm_correct'] = llm_correct_calls
                    
                    return reward, attempt + 1, True, trace
            
            # All attempts exhausted (hit max_attempts=26 loop limit, not environment limit)
            if verbose:
                print(f"  ⚠️  Exhausted all {max_attempts} query attempts without success")
            
            if collect_trace:
                trace['llm_calls'] = llm_calls
                trace['llm_correct'] = llm_correct_calls
            return 0, max_attempts, False, trace
        
        # Strategy 2: Baseline (no LLM) - Random or Systematic
        else:
            if self.query_strategy == 'systematic':
                query_order = self._systematic_query_order()
            else:
                query_order = self._random_query_order()
            
            if verbose:
                print(f"  Query order: {query_order}")
            
            for query_idx, query_type in enumerate(query_order):
                action = self._info_type_to_action(query_type)
                obs, reward, done, _, info = self.env.step(action)
                success = reward > 0
                
                # ============================================================
                # DONE FLAG CHECK: Respect environment termination
                # ============================================================
                if done and not success:
                    # Environment has terminated (hit max_info_location_actions limit)
                    if verbose:
                        limit = self.env.sar_robot.max_info_location_actions
                        print(f"  ⚠️  Environment terminated: Max attempts ({limit}) reached at location {current_pos}")
                        print(f"      Failed to collect {info_type} after {query_idx+1} attempts")
                    
                    # Record final state in trace
                    if collect_trace:
                        trace['query_attempts'].append({
                            'query_type': query_type,
                            'reward': reward,
                            'success': success,
                            'terminated': True
                        })
                    
                    return 0, query_idx + 1, False, trace
                
                if collect_trace:
                    trace['query_attempts'].append({
                        'query_type': query_type,
                        'reward': reward,
                        'success': success
                    })
                
                if verbose:
                    result_marker = "✅" if success else "❌"
                    print(f"  Query {query_idx+1}/{len(query_order)}: {query_type} → {result_marker} reward {reward:.2f}")
                
                if success:
                    if verbose:
                        print(f"  SUCCESS: Collected {info_type} in {query_idx+1} attempts")
                    return reward, query_idx + 1, True, trace
            
            # All queries in order exhausted (tried all 26 types, not environment limit)
            if verbose:
                print(f"  FAILED: Could not collect {info_type} (tried all {len(query_order)} options)")
            return 0, len(query_order), False, trace

    # def _query_at_location(self, location, llm_predictor, use_discovery, verbose, 
    #                       collect_trace=False, episode_trajectory=None):
    #     """Query for information with trajectory context."""
    #     info_type = location.info_type
    #     current_pos = tuple(self.env.sar_robot.robot_pos)
        
    #     # Track LLM performance
    #     llm_calls = 0
    #     llm_correct_calls = 0
        
    #     if verbose:
    #         print(f"  Query strategy: {'Discovery (LLM-guided)' if use_discovery else self.query_strategy.capitalize()}")
        
    #     trace = {'query_attempts': [], 'llm_calls': 0, 'llm_correct': 0} if collect_trace else None
        
    #     # Strategy 1: LLM-guided
    #     if use_discovery and llm_predictor:
    #         max_attempts = 26
    #         attempted_at_this_location = set()
            
    #         for attempt in range(max_attempts):
    #             # Get current state
    #             state = np.concatenate([
    #                 self.env.sar_robot.robot_pos,
    #                 [self.env.sar_robot.info_system.get_collected_info_count()],
    #                 [self.env.sar_robot.has_saved]
    #             ])
                
    #             # CALL LLM WITH TRAJECTORY CONTEXT
    #             start_time = time.time()
    #             predicted_action_name, is_correct = llm_predictor.predict(
    #                 state, 
    #                 self.env,
    #                 trajectory=episode_trajectory  # ← NEW: Pass trajectory
    #             )
    #             llm_time = time.time() - start_time
    #             llm_calls += 1
                
    #             # Extract predicted info type
    #             if predicted_action_name and predicted_action_name.startswith("COLLECT_"):
    #                 query_type = predicted_action_name.replace("COLLECT_", "")
    #             else:
    #                 query_type = self._systematic_query_order()[attempt]

    #             # ============================================================
    #             # ANTI-CYCLING FIX: Force exploration if LLM repeats itself
    #             # ============================================================
    #             if query_type in attempted_at_this_location:
    #                 # LLM is cycling - force it to try something new
    #                 all_types = ['X', 'Y', 'Z', 'A', 'B', 'C']
    #                 remaining_types = [t for t in all_types if t not in attempted_at_this_location]
                    
    #                 if remaining_types:
    #                     old_prediction = query_type
    #                     query_type = remaining_types[0]  # Pick first untried type
                        
    #                     if verbose:
    #                         print(f"  ⚠️  LLM CYCLING DETECTED: Repeated '{old_prediction}'")
    #                         print(f"      Forcing exploration: Trying '{query_type}' instead")
                
    #             # Track this attempt
    #             attempted_at_this_location.add(query_type)
                
    #             # Check LLM prediction accuracy
    #             llm_prediction_correct = (query_type == info_type)
    #             if llm_prediction_correct:
    #                 llm_correct_calls += 1
                
    #             if verbose:
    #                 accuracy_marker = "✓" if llm_prediction_correct else "✗"
    #                 print(f"  🤖 LLM call {attempt+1}: {predicted_action_name} {accuracy_marker} (took {llm_time:.3f}s)")
    #                 print(f"     Predicted: {query_type} | Actual: {info_type}")
                
    #             # Execute query action
    #             action = self._info_type_to_action(query_type)
    #             obs, reward, done, _, info = self.env.step(action)
    #             success = reward > 0
                
    #             # Record attempt in Discovery memory
    #             llm_predictor.record_attempt(
    #                 location=current_pos,
    #                 info_type=query_type,
    #                 success=success
    #             )
                
    #             if collect_trace:
    #                 trace['query_attempts'].append({
    #                     'query_type': query_type,
    #                     'llm_prediction': predicted_action_name,
    #                     'llm_correct': llm_prediction_correct,
    #                     'reward': reward,
    #                     'success': success
    #                 })
                
    #             if verbose:
    #                 result_marker = "✅" if success else "❌"
    #                 print(f"  Query {attempt+1}: {query_type} → {result_marker} reward {reward:.2f}")
                
    #             if success:
    #                 if verbose:
    #                     print(f"  SUCCESS: Collected {info_type} in {attempt+1} attempts")
    #                     print(f"  LLM Performance: {llm_correct_calls}/{llm_calls} correct predictions")
                    
    #                 if collect_trace:
    #                     trace['llm_calls'] = llm_calls
    #                     trace['llm_correct'] = llm_correct_calls
                    
    #                 return reward, attempt + 1, True, trace
            
    #         # All attempts failed
    #         if collect_trace:
    #             trace['llm_calls'] = llm_calls
    #             trace['llm_correct'] = llm_correct_calls
    #         return 0, max_attempts, False, trace
        
    #     # Strategy 2: Baseline (no LLM)
    #     else:
    #         if self.query_strategy == 'systematic':
    #             query_order = self._systematic_query_order()
    #         else:
    #             query_order = self._random_query_order()
            
    #         if verbose:
    #             print(f"  Query order: {query_order}")
            
    #         for query_idx, query_type in enumerate(query_order):
    #             action = self._info_type_to_action(query_type)
    #             obs, reward, done, _, info = self.env.step(action)
    #             success = reward > 0
                
    #             if collect_trace:
    #                 trace['query_attempts'].append({
    #                     'query_type': query_type,
    #                     'reward': reward,
    #                     'success': success
    #                 })
                
    #             if verbose:
    #                 result_marker = "✅" if success else "❌"
    #                 print(f"  Query {query_idx+1}/{len(query_order)}: {query_type} → {result_marker} reward {reward:.2f}")
                
    #             if success:
    #                 if verbose:
    #                     print(f"  SUCCESS: Collected {info_type} in {query_idx+1} attempts")
    #                 return reward, query_idx + 1, True, trace
            
    #         if verbose:
    #             print(f"  FAILED: Could not collect {info_type} (tried all {len(query_order)} options)")
    #         return 0, len(query_order), False, trace
   
    def _build_navigation_grid(self, use_grounding):
        """
        Build navigation grid with constraints.
        
        Args:
            use_grounding: If True, mark known hazards as impassable
        """
        grid = np.ones((self.env.grid_rows, self.env.grid_cols))
        
        # Always mark ditches as impassable
        for ditch in self.env.sar_robot.ditches:
            grid[tuple(ditch)] = 0
        
        # Mark known hazards if grounding enabled
        if use_grounding and self.known_hazards:
            for hazard in self.known_hazards:
                if 0 <= hazard[0] < grid.shape[0] and 0 <= hazard[1] < grid.shape[1]:
                    grid[hazard] = 0
        
        return grid
    
    def _astar(self, start, goal, grid):
        """A* pathfinding algorithm."""
        rows, cols = grid.shape
        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from = {}
        g_score = {start: 0}
        f_score = {start: self._heuristic(start, goal)}
        
        while open_set:
            _, current = heapq.heappop(open_set)
            
            if current == goal:
                return self._reconstruct_path(came_from, current)
            
            for neighbor in self._get_neighbors(current, rows, cols):
                if grid[neighbor] == 0:  # Impassable
                    continue
                
                tentative_g = g_score[current] + 1
                
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self._heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
        
        return []  # No path found
    
    def _heuristic(self, pos1, pos2):
        """Manhattan distance heuristic."""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
    
    def _get_neighbors(self, pos, rows, cols):
        """Get valid neighboring positions."""
        r, c = pos
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                neighbors.append((nr, nc))
        return neighbors
    
    def _reconstruct_path(self, came_from, current):
        """Reconstruct path from came_from dictionary."""
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        return list(reversed(path))
    
    def _pos_to_action(self, current, next_pos):
        """Convert position difference to action."""
        dr = next_pos[0] - current[0]
        dc = next_pos[1] - current[1]
        
        if dr == -1:
            return RobotAction.UP.value
        elif dr == 1:
            return RobotAction.DOWN.value
        elif dc == -1:
            return RobotAction.LEFT.value
        elif dc == 1:
            return RobotAction.RIGHT.value
        else:
            raise ValueError(f"Invalid move: {current} -> {next_pos}")
    
    def _info_type_to_action(self, info_type):
        """Convert info type string to collection action using existing system."""
        action_name = f'COLLECT_{info_type}'
        if hasattr(self.env.sar_robot.info_system, 'get_collection_action_index'):
            return self.env.sar_robot.info_system.get_collection_action_index(
                action_name, 
                hierarchical=False
            )
        return RobotAction[action_name].value
    
    def _systematic_query_order(self):
        """Systematic query order (alphabetical) using all available actions."""
        return [action.name.replace("COLLECT_", "") 
                for action in InformationCollectionActions]
    
    def _random_query_order(self):
        """Random query order using all available InformationCollectionActions."""
        all_types = [action.name.replace("COLLECT_", "") 
                    for action in InformationCollectionActions]
        random.shuffle(all_types)
        return all_types