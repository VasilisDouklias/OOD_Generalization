import os

import crafter
import stable_baselines3 as sb3
from stable_baselines3.common.vec_env import VecFrameStack
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.base_class import BaseAlgorithm

import framework

import gym
import numpy as np

class CurriculumRewardWrapper(gym.Wrapper):

    SURVIVAL = {
        "collect_drink",
        "eat_plant",
        "eat_cow",
        "wake_up",
    }

    EXPLORATION = {
        "collect_wood",
        "collect_sapling",
        "collect_stone",
        "collect_coal",
        "collect_iron",
        "collect_diamond",
    }

    CRAFTING = {
        "make_wood_pickaxe",
        "make_stone_pickaxe",
        "make_iron_pickaxe",
        "make_wood_sword",
        "make_stone_sword",
        "make_iron_sword",
    }

    def __init__(self, env, total_steps=1_000_000):
        super().__init__(env)

        self.total_steps = total_steps
        self.global_step = 0

        self.boundaries = [
            150_000,
            350_000,
            600_000,
        ]

        self.episode_unlocked = set()
        self.current_stage = 1

    def reset(self, **kwargs):
        self.episode_unlocked = set()
        return self.env.reset(**kwargs)

    def get_stage(self, step):

        if step < self.boundaries[0]:
            return 1

        elif step < self.boundaries[1]:
            return 2

        elif step < self.boundaries[2]:
            return 3

        return 4

    def step(self, action):
        obs, reward, done, info = self.env.step(action)

        stage = self.get_stage(self.global_step)
        self.global_step += 1

        if stage != self.current_stage:
            self.current_stage = stage
            print(f"\nCurriculum: entering stage {stage}")

        original_reward = float(info["reward"])

        # Stage 4: original Crafter reward only
        if stage == 4:
            info["curriculum_stage"] = stage
            info["curriculum_bonus"] = 0.0
            info["original_reward"] = original_reward
            info["curriculum_reward"] = float(reward)
            return obs, reward, done, info

        achievements = info["achievements"]

        newly_unlocked = {
            name for name, count in achievements.items()
            if count > 0 and name not in self.episode_unlocked
        }
        self.episode_unlocked.update(newly_unlocked)

        # Remove original generic achievement bonus
        base_reward = float(reward)
        if newly_unlocked:
            base_reward -= 1.0

        if stage == 1:
            target = self.SURVIVAL
        elif stage == 2:
            target = self.EXPLORATION
        else:
            target = self.CRAFTING

        achievement_reward = float(len(newly_unlocked.intersection(target)))
        shaped_reward = base_reward + achievement_reward

        # ADD: curriculum logging fields
        info["curriculum_stage"] = stage
        info["curriculum_bonus"] = achievement_reward
        info["original_reward"] = original_reward
        info["curriculum_reward"] = shaped_reward

        return obs, shaped_reward, done, info


def evaluate_crafter_score(model, env, num_episodes=100, deterministic=True):
    """
    Evaluate a trained Crafter policy over a fixed number of episodes.

    Returns:
        crafter_score: Geometric mean of achievement success percentages.
        achievement_percentages: Percentage of episodes achieving each task.
        mean_reward: Mean episode reward.
        std_reward: Standard deviation of episode reward.
    """

    obs = env.reset()

    episode_achievements = []
    episode_rewards = []

    current_episode_reward = 0.0
    completed_episodes = 0

    # RecurrentPPO needs these to manage LSTM state across episodes.
    state = None
    episode_starts = np.ones((env.num_envs,), dtype=bool)

    while completed_episodes < num_episodes:

        action, state = model.predict(
            obs,
            state=state,
            episode_start=episode_starts,
            deterministic=deterministic,
        )

        obs, rewards, dones, infos = env.step(action)

        current_episode_reward += float(rewards[0])
        episode_starts = dones

        if dones[0]:
            info = infos[0]

            # Crafter reports cumulative achievement counts.
            achievements = info["achievements"]

            episode_achievements.append({
                name: int(count >= 1)
                for name, count in achievements.items()
            })

            episode_rewards.append(current_episode_reward)

            completed_episodes += 1
            current_episode_reward = 0.0

    # Use all achievement names, including those never achieved.
    achievement_names = sorted(episode_achievements[0].keys())

    if len(achievement_names) != 22:
        raise ValueError(
            f"Expected 22 Crafter achievements, "
            f"but found {len(achievement_names)}: {achievement_names}"
        )

    # Calculate achievement success percentages.
    achievement_percentages = {}

    for name in achievement_names:
        successes = sum(
            episode[name] for episode in episode_achievements
        )

        achievement_percentages[name] = (
            100.0 * successes / num_episodes
        )

    # Crafter score: geometric mean of (1 + achievement percentage).
    percentages = np.array(
        list(achievement_percentages.values()),
        dtype=np.float64,
    )

    crafter_score = float(
        np.exp(np.mean(np.log1p(percentages))) - 1
    )

    mean_reward = float(np.mean(episode_rewards))
    std_reward = float(np.std(episode_rewards))

    return (
        crafter_score,
        achievement_percentages,
        mean_reward,
        std_reward,
    )


class RLTaskCRF:
    def __init__(self, helper: framework.helpers.TrainingHelper):
        self.helper = helper
        self.env_train = self.create_train_env()
        self.env_valid_deterministic = self.create_valid_env(env_prefix='valid_det', log_every_n_episodes=1)
        self.env_valid_stochastic = self.create_valid_env(env_prefix='valid_sto', log_every_n_episodes=1)
        self.model = self.create_model()
        framework.helpers.model_info.print_model_size(self.model.policy)
    
    # def create_train_env(self):
    #     return self.create_single_env(env_prefix='train', el_vars=self.helper.args.el_vars, el_freq=self.helper.args.el_freq_train, el_app_freq=self.helper.args.el_app_freq_train)


    def create_train_env(self):
        return self.create_single_env(env_prefix='train', el_vars=self.helper.args.el_vars, el_freq=self.helper.args.el_freq_train, el_app_freq=self.helper.args.el_app_freq_train, curriculum=True,)
    
    def create_valid_env(
        self,
        env_prefix,
        save_video=False,
        log_every_n_episodes=None,
        el_freq=None,
        el_app_freq=None,
    ):
        if el_freq is None:
            el_freq = self.helper.args.el_freq_valid

        if el_app_freq is None:
            el_app_freq = self.helper.args.el_app_freq_valid

        return self.create_single_env(
            env_prefix=env_prefix,
            seed=0,
            save_video=save_video,
            log_every_n_episodes=log_every_n_episodes,
            el_vars=self.helper.args.el_vars,
            el_freq=el_freq,
            el_app_freq=el_app_freq,
        )

    # def create_single_env(self, env_prefix='train', seed=None, save_video=False, log_every_n_episodes=None, el_vars='', el_freq='100,0,0,0', el_app_freq='sssss'):

    def create_single_env(self, env_prefix='train', seed=None, save_video=False, log_every_n_episodes=None, el_vars='', el_freq='100,0,0,0', el_app_freq='sssss', curriculum=False):
        env = crafter.Env(
            size=(self.helper.args.crf.size, self.helper.args.crf.size), 
            render_scoreboard=self.helper.args.crf.render_scoreboard,
            seed=seed,
            length=self.helper.args.crf.max_ep_len,
            el_vars=el_vars,
            el_freq=el_freq,
            el_app_freq=el_app_freq,
        )
        if curriculum:
            env = CurriculumRewardWrapper(
                env,
                total_steps=self.helper.args.max_train_steps
            )
        env = crafter.Recorder(
            env,
            os.path.join(self.helper.save_dir, f'crafter-episodes-{env_prefix}'),
            self.helper,
            env_prefix=env_prefix,
            save_stats=True,
            save_video=save_video,
            save_episode=False,
            log_every_n_episodes=log_every_n_episodes,
        )
        env = BaseAlgorithm._wrap_env(env)
        env = VecFrameStack(env, n_stack=1, n_skip=1)
        return env

    def create_model(self):
        if self.helper.args.ppo.recurrent:
            model = sb3.RecurrentPPO(
                self.helper, 
                self.env_train, 
                verbose=1
            )
        else:
            model = sb3.PPO(
                self.helper, 
                self.env_train, 
                verbose=1
            )
        return model

    def train(self):
        try:
            print('-' * 89)
            print(f'Starting training for max {self.helper.args.max_train_steps} steps')
            print("At any point you can hit Ctrl + C to break out of the training loop early.")

            self.model.learn(
                total_timesteps=self.helper.args.max_train_steps,
                eval_env_det=self.env_valid_deterministic,
                eval_env_sto=self.env_valid_stochastic,
                eval_freq=self.helper.args.eval_n_steps,
                n_eval_episodes=self.helper.args.eval_n_episodes,
            )

        except KeyboardInterrupt:
            print('-' * 89)
            print('KeyboardInterrupt signal received. Exiting early from training.')
    

    def test(self):
        num_episodes = 100

        # These are your current evaluation distributions.
        # We will correct the appearance-OOD settings in section 3.
        self.env_test_deterministic = self.create_valid_env(
            env_prefix='test_det',
            save_video=False,
            log_every_n_episodes=None,
            el_freq='0,33,33,34',
            el_app_freq='sssss',
        )

        self.env_test_stochastic = self.create_valid_env(
            env_prefix='test_sto',
            save_video=False,
            log_every_n_episodes=None,
            el_freq='0,33,33,34',
            el_app_freq='sssss',
        )

        # --------------------------------------------------
        # Deterministic evaluation
        # --------------------------------------------------
        (
            score_det,
            achievements_det,
            reward_det_mean,
            reward_det_std,
        ) = evaluate_crafter_score(
            self.model,
            self.env_test_deterministic,
            num_episodes=num_episodes,
            deterministic=True,
        )

        print("\n========== DETERMINISTIC EVALUATION ==========")
        print(f"Episodes: {num_episodes}")
        print(f"Crafter Score: {score_det:.3f}")
        print(
            f"Mean episode reward: "
            f"{reward_det_mean:.3f} +/- {reward_det_std:.3f}"
        )

        print("\nAchievement success percentages:")
        for name, percentage in achievements_det.items():
            print(f"{name:25s}: {percentage:6.2f}%")

        self.helper.log({
            'eval_final/crafter_score_det': score_det,
            'eval_final/reward_det_mean': reward_det_mean,
            'eval_final/reward_det_std': reward_det_std,
            **{
                f'eval_final/achievement_det/{name}': percentage
                for name, percentage in achievements_det.items()
            },
        }, step=self.helper.state.step)

        # --------------------------------------------------
        # Stochastic evaluation
        # --------------------------------------------------
        (
            score_stoch,
            achievements_stoch,
            reward_stoch_mean,
            reward_stoch_std,
        ) = evaluate_crafter_score(
            self.model,
            self.env_test_stochastic,
            num_episodes=num_episodes,
            deterministic=False,
        )

        print("\n========== STOCHASTIC EVALUATION ==========")
        print(f"Episodes: {num_episodes}")
        print(f"Crafter Score: {score_stoch:.3f}")
        print(
            f"Mean episode reward: "
            f"{reward_stoch_mean:.3f} +/- {reward_stoch_std:.3f}"
        )

        print("\nAchievement success percentages:")
        for name, percentage in achievements_stoch.items():
            print(f"{name:25s}: {percentage:6.2f}%")

        self.helper.log({
            'eval_final/crafter_score_stoch': score_stoch,
            'eval_final/reward_stoch_mean': reward_stoch_mean,
            'eval_final/reward_stoch_std': reward_stoch_std,
            **{
                f'eval_final/achievement_stoch/{name}': percentage
                for name, percentage in achievements_stoch.items()
            },
        }, step=self.helper.state.step)

