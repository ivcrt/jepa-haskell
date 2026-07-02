{-|
Module      : Train
Description : JEPA world-model training loop (Adam + EMA target + stop-gradient).

Canonical hasktorch pattern: 'mkAdam' over the trainable parameters (online
encoder + predictor — /never/ the target encoder), 'foldLoop' over steps, and
'runStep' on a 'Trainable' wrapper for an unambiguous 'Parameterized' instance.

After each step the target encoder is EMA-blended toward the online encoder
(τ≈0.99). The target latent is 'detach'ed (stop-gradient).

See plan.md §7.
-}
module Train
  ( TrainConfig(..)
  , defaultTrainConfig
  , train
  ) where

import Control.Monad (when)
import Torch

import Data.Collect (Dataset, sampleBatch)
import Env.GridWorld (GridWorld, obsDim, sizeN)
import Model.Encoder
import Model.Predictor
import Model.WorldModel

------------------------------------------------------------------------------
-- Configuration
------------------------------------------------------------------------------

-- | Hyperparameters for training.
data TrainConfig = TrainConfig
  { tcLatentDim  :: !Int     -- ^ latent width (default 32)
  , tcHiddenDim  :: !Int     -- ^ hidden MLP width (default 128)
  , tcBatchSize  :: !Int     -- ^ minibatch size B (default 256)
  , tcLr         :: !Float   -- ^ learning rate (default 1e-3)
  , tcNumSteps   :: !Int     -- ^ number of optimiser steps (default 5000)
  , tcEmaTau     :: !Float   -- ^ EMA momentum τ (default 0.99)
  , tcBeta1      :: !Float   -- ^ Adam β1 (default 0.9)
  , tcBeta2      :: !Float   -- ^ Adam β2 (default 0.999)
  , tcLogEvery   :: !Int     -- ^ log loss every N steps (default 100)
  } deriving (Show)

-- | Pedagogical defaults from plan.md §5 / Recommendations.
defaultTrainConfig :: TrainConfig
defaultTrainConfig = TrainConfig
  { tcLatentDim = 32
  , tcHiddenDim = 128
  , tcBatchSize = 256
  , tcLr        = 1e-3
  , tcNumSteps  = 5000
  , tcEmaTau    = 0.99
  , tcBeta1     = 0.9
  , tcBeta2     = 0.999
  , tcLogEvery  = 100
  }

------------------------------------------------------------------------------
-- Training loop
------------------------------------------------------------------------------

-- | Train a JEPA world model on the given dataset. Returns the trained
-- 'WorldModel' (online encoder + predictor + EMA target encoder).
train :: GridWorld -> Dataset -> TrainConfig -> IO WorldModel
train g ds cfg = do
  let obsD = obsDim g
      actD = 4

  -- Initialise the world model (target = copy of online).
  wm0 <- initWorldModel obsD actD (tcLatentDim cfg) (tcHiddenDim cfg)

  -- Adam optimiser over the TRAINABLE parameters only (online + predictor).
  -- The target encoder is intentionally excluded.
  let trainable0 = Trainable (onlineEnc wm0) (predictor wm0)
      optim0  = mkAdam 0 (tcBeta1 cfg) (tcBeta2 cfg) (flattenParameters trainable0)
      lr      = asTensor (tcLr cfg)

  (final, _) <- foldLoop (wm0, optim0) (tcNumSteps cfg) $ \(wm, optim) i -> do
    -- 1. Sample a minibatch.
    (obsT, actT, obsTp1) <- sampleBatch ds (tcBatchSize cfg)

    -- 2. Forward pass.
    let s_t    = encode (onlineEnc wm) obsT              -- [B, latDim]
        s_pred = predictNext (predictor wm) s_t actT     -- [B, latDim]
    -- Target latent, stop-gradiented. 'detach' is IO, so 'targetEncode' is IO.
    s_target <- targetEncode (targetEnc wm) obsTp1       -- [B, latDim], no grad

    -- 3. Loss: smooth-L1 in latent space.
    let loss = predLoss s_pred s_target

    -- 4. Log periodically.
    when (tcLogEvery cfg > 0 && i `mod` tcLogEvery == 0) $
      putStrLn $ "step " ++ show i ++ "  loss " ++ show (asValue loss :: Float)

    -- 5. Optimiser step on the Trainable (online encoder + predictor).
    --    The target encoder is never passed to runStep.
    let curTrainable = Trainable (onlineEnc wm) (predictor wm)
    (trained, optim') <- runStep curTrainable optim loss lr
    let (onlineEnc', predictor') = case trained of Trainable e p -> (e, p)

    -- 6. EMA update of the target encoder (no gradient).
    targetEnc' <- emaUpdate (tcEmaTau cfg) (targetEnc wm) onlineEnc'

    pure (WorldModel onlineEnc' predictor' targetEnc', optim')

  pure final
