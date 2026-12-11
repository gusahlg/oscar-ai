pub mod executor;
pub mod features;
pub mod start_net;
pub mod strategy_net;
pub mod weights;

pub use executor::{
    execute_strategy_decision, execute_strategy_decision_with_state, grandmaster_teacher_decision,
    FrontAiAgent,
};
pub use features::{
    extract_strategy_obs, extract_strategy_obs_with_state, AgentRuntimeState, ReserveGoal,
    StrategyObs, ENTITY_DIM, GLOBAL_DIM, MAP_CH, MAP_GRID, MAX_ENTITIES, NUM_ECON_ACTIONS,
    NUM_MIL_ACTIONS, NUM_RATIO_ACTIONS, NUM_SPECIAL_ACTIONS, RATIO_BUCKETS,
};
pub use start_net::{
    extract_start_features, extract_start_features_from_sim, heuristic_score_candidates,
    StartFeatures, StartLocationNet, START_CANDIDATES, START_GRID, START_LOCAL_DIM, START_MAP_CH,
};
pub use strategy_net::{SamplingConfig, StrategyDecision, StrategyNet, StrategyOutput};
pub use weights::{Tensor, WeightStore};
