{-|
Module      : Eval
Description : Sanity checks for the trained JEPA world model (plan.md §9).

Implements:
  1. Latent collapse detection — per-dimension std over the batch (uses
     'stdMeanDim' since base 'std' is whole-tensor only in hasktorch 0.2.1.x).
  2. Trivial identity-baseline comparison — does the predictor beat "next = now"?
  3. Action-conditional consistency — different actions from the same state
     must yield different predicted latents.
  4. Latent rollout — autoregressively apply the predictor over an action
     sequence and compare to the real encoded trajectory.

See plan.md §9.
-}
module Eval
  ( runSanityChecks
  , perDimStd
  , identityBaselineLoss
  , actionConsistency
  , latentRollout
  ) where

import Control.Monad (forM_, when)
import Torch

import Data.Collect (Dataset, sampleBatch, dGrid)
import Env.GridWorld (GridWorld, obsDim, allActions, actionToTensor, step)
import Model.WorldModel

------------------------------------------------------------------------------
-- Helpers
------------------------------------------------------------------------------

-- | A small epsilon for "is this collapsed?" decisions.
collapseThreshold :: Float
collapseThreshold = 1e-2

------------------------------------------------------------------------------
-- 1. Collapse detection: per-dimension std over the batch.
------------------------------------------------------------------------------

-- | Standard deviation of each latent dimension across the batch.
--
-- @latents@ is @[B, latDim]@. We compute std along the batch axis (dim 0).
-- hasktorch 0.2.1.x exposes 'stdMeanDim' (not a standalone @stdDim@), so we use
-- that and discard the mean.
perDimStd :: Tensor      -- ^ latents [B, latDim]
          -> Tensor      -- ^ per-dim std [latDim] (or [1, latDim] keepDim)
perDimStd latents =
  let (stdT, _meanT) = stdMeanDim (Dim 0) False KeepDim latents
  in stdT

------------------------------------------------------------------------------
-- 2. Identity baseline.
------------------------------------------------------------------------------

-- | Loss of the trivial "next latent = current latent" baseline
-- (ŝ_{t+1} = s_t). The trained predictor should do strictly better than this,
-- otherwise it is ignoring the action.
identityBaselineLoss :: Tensor   -- ^ current latent s_t   [B, latDim]
                     -> Tensor   -- ^ target latent s_{t+1} [B, latDim]
                     -> Tensor
identityBaselineLoss s_t target = smoothL1Loss ReduceMean s_t target

------------------------------------------------------------------------------
-- 3. Action-conditional consistency.
------------------------------------------------------------------------------

-- | For one fixed observation, run the predictor with each of the 4 actions
-- and check the predicted latents differ. Returns the per-action predicted
-- latents as rows of a @[4, latDim]@ tensor and prints pairwise distances.
actionConsistency :: WorldModel -> GridWorld -> IO ()
actionConsistency wm g = do
  -- Pick the top-left cell as a canonical fixed state.
  let pos      = (0, 0) :: (Int, Int)
      obsT     = obsToTensor g pos `reshape` [1, obsDim g]
      s_t      = encode (onlineEnc wm) obsT          -- [1, latDim]
      acts     = allActions
      -- Predict the latent for each action.
      predFor a = predictNext (predictor wm) s_t (actionToTensor a `reshape` [1, 4])
      preds     = map predFor acts                   -- each [1, latDim]
      stacked   = cat (Dim 0) preds                  -- [4, latDim]
  putStrLn "Action-conditional consistency:"
  putStrLn $ "  predicted-latent L2 distances between action 0 and others:"
  let row0 = select 0 0 stacked                       -- [latDim]  (action Up)
  forM_ [1 .. 3] $ \j -> do
    let rowj = select 0 j stacked
        -- ||a - b||_2  (over the latDim axis); squeeze to a scalar.
        diff  = row0 - rowj
        sq    = mulScalar (1.0 :: Float) diff * diff
        dist2 = asValue (sumAll sq) :: Float
    putStrLn $ "    action " ++ show j ++ " : dist = " ++ show (sqrt dist2)

------------------------------------------------------------------------------
-- 4. Latent rollout (autoregressive prediction).
------------------------------------------------------------------------------

-- | Encode an initial observation, then apply the predictor autoregressively
-- for @horizon@ steps along a fixed action sequence, comparing each predicted
-- latent to the true encoded latent (from the online encoder) of the real
-- trajectory. The error should grow with the horizon but stay bounded short-term.
latentRollout :: WorldModel
              -> GridWorld
              -> (Int, Int)     -- ^ start position
              -> Int            -- ^ horizon
              -> IO ()
latentRollout wm g start horizon = do
  let actSeq = take horizon (cycle (allActions :: [Action]))
      -- Compute the real trajectory positions and their true latents.
      goPos _ [] = []
      goPos p (a : as) = let p' = step g p a in p' : goPos p' as
      realPositions = start : goPos start actSeq
      trueLatents = [ encode (onlineEnc wm) (obsToTensor g p `reshape` [1, obsDim g])
                    | p <- realPositions ]
      -- Roll out the predictor.
      rollout :: Tensor -> [Action] -> [Tensor]
      rollout _ [] = []
      rollout s (a : as) =
        let s' = predictNext (predictor wm) s (actionToTensor a `reshape` [1, 4])
        in s' : rollout s' as
      predLatents = rollout (head trueLatents) actSeq
  putStrLn $ "Latent rollout from " ++ show start ++ " (horizon " ++ show horizon ++ "):"
  forM_ (zip3 [1 ..] (tail trueLatents) predLatents) $ \(i, trueL, predL) -> do
    let diff  = trueL - predL
        dist2 = asValue (sumAll (mulScalar (1.0 :: Float) diff * diff)) :: Float
    putStrLn $ "    step " ++ show i ++ " : latent L2 dist = " ++ show (sqrt dist2)

------------------------------------------------------------------------------
-- Orchestrator
------------------------------------------------------------------------------

-- | Run the battery of sanity checks on a trained world model.
runSanityChecks :: WorldModel -> Dataset -> IO ()
runSanityChecks wm ds = do
  let g  = dGrid ds
  putStrLn "============================================================"
  putStrLn "SANITY CHECKS"
  putStrLn "============================================================"

  -- (1) Collapse detection on a fresh batch.
  (obsT, _actT, obsTp1) <- sampleBatch ds 256
  let latents = encode (onlineEnc wm) obsT           -- [B, latDim]
      stds    = perDimStd latents                    -- per-dim std
      stdList = asValue (squeezeAll stds) :: [Float]
      meanStd = sum stdList / fromIntegral (length stdList)
  putStrLn $ "Collapse detection:"
  putStrLn $ "  per-dim latent std (min,max,mean) = "
          ++ show (minimum stdList) ++ ", " ++ show (maximum stdList)
          ++ ", " ++ show meanStd
  when (meanStd < collapseThreshold) $
    putStrLn $ "  WARNING: mean per-dim std < " ++ show collapseThreshold
            ++ " → likely COLLAPSE. Increase τ, check detach, or try VICReg."

  -- (2) Identity baseline comparison.
  let s_t      = latents
      s_target = encode (onlineEnc wm) obsTp1        -- use online as a proxy target
      baseLoss = asValue (identityBaselineLoss s_t s_target) :: Float
      modelLoss= asValue (smoothL1Loss ReduceMean
                            (predictNext (predictor wm) s_t _actT) s_target) :: Float
  putStrLn $ "Baseline comparison:"
  putStrLn $ "  identity-baseline loss (ŝ_{t+1}=s_t) = " ++ show baseLoss
  putStrLn $ "  model loss                            = " ++ show modelLoss
  when (modelLoss >= baseLoss) $
    putStrLn "  WARNING: model does NOT beat the identity baseline → action ignored."

  -- (3) Action-conditional consistency.
  actionConsistency wm g

  -- (4) Latent rollout.
  latentRollout wm g (0, 0) 8

  putStrLn "============================================================"
