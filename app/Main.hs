{-|
Module      : Main
Description : Entry point: collect data -> train the JEPA world model -> sanity checks.

Pipeline (plan.md Recommendations §1-3):
  1. Build the gridworld (5×5) and collect ~20 000 transitions (random policy).
  2. Train the world model (Adam, smooth-L1 latent loss, EMA target, stop-grad).
  3. Run the §9 sanity checks (collapse, identity baseline, action consistency,
     latent rollout).

Run (on Linux/macOS, once libtorch is available):
  cabal run jepa-worldmodel
-}
module Main (main) where

import Env.GridWorld
import Data.Collect
import Train
import Eval

-- | Hyperparameters tunable from a single place (plan.md §5 / Recommendations).
nTransitions :: Int
nTransitions = 20000

collectSeed :: Int
collectSeed = 12345

main :: IO ()
main = do
  putStrLn "JEPA world model (hasktorch) — gridworld"
  putStrLn "=========================================="

  -- 1. Environment + data collection.
  let g = defaultGrid
  putStrLn $ "Gridworld: " ++ show (sizeN g) ++ "x" ++ show (sizeN g)
         ++ "  (obsDim=" ++ show (obsDim g) ++ ", actDim=" ++ show actDim ++ ")"
  putStrLn $ "Collecting " ++ show nTransitions ++ " transitions (random policy)..."
  ds <- makeDataset g collectSeed nTransitions
  putStrLn $ "Collected " ++ show (length (dTransitions ds)) ++ " transitions."

  -- 2. Train.
  let cfg = defaultTrainConfig
  putStrLn $ "Training: latentDim=" ++ show (tcLatentDim cfg)
         ++ ", hidden=" ++ show (tcHiddenDim cfg)
         ++ ", batch=" ++ show (tcBatchSize cfg)
         ++ ", lr=" ++ show (tcLr cfg)
         ++ ", steps=" ++ show (tcNumSteps cfg)
         ++ ", emaTau=" ++ show (tcEmaTau cfg)
  wm <- train g ds cfg
  putStrLn "Training complete."

  -- 3. Sanity checks (plan.md §9).
  runSanityChecks wm ds
