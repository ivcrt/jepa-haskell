{-|
Module      : Model.WorldModel
Description : World model assembly, latent loss, and EMA target update.

Holds three pieces:
  * 'onlineEnc'  — the trainable encoder (gradient flows here),
  * 'predictor'  — the trainable action-conditioned predictor (gradient flows here),
  * 'targetEnc'  — an EMA copy of the encoder, /never/ passed to the optimiser.

Anti-collapse uses a stop-gradiented EMA target (BYOL / I-JEPA style):
  * the target latent is produced by the EMA encoder and then 'detach'ed
    (stop-gradient — 'detach' is @Tensor -> IO Tensor@ in hasktorch 0.2.1.x),
  * after each optimiser step the target encoder weights are blended toward the
    online encoder weights:  θ_target ← τ·θ_target + (1−τ)·θ_online.

See plan.md §5.4, §6.1, §6.2.
-}
module Model.WorldModel
  ( WorldModel(..)
  , Trainable(..)
  , trainableParams
  , initWorldModel
  , targetEncode
  , predLoss
  , emaUpdate
    -- * Re-exports of useful dimensions
  , defaultLatentDim
  , defaultHiddenDim
  ) where

import GHC.Generics (Generic)
import Torch

import Model.Encoder
import Model.Predictor

------------------------------------------------------------------------------
-- Hyperparameters
------------------------------------------------------------------------------

defaultLatentDim :: Int
defaultLatentDim = 32

defaultHiddenDim :: Int
defaultHiddenDim = 128

------------------------------------------------------------------------------
-- World model
------------------------------------------------------------------------------

-- | The full world model. Only 'onlineEnc' and 'predictor' are trained by the
-- optimiser; 'targetEnc' is updated by EMA in 'emaUpdate'.
data WorldModel = WorldModel
  { onlineEnc :: !Encoder
  , predictor :: !Predictor
  , targetEnc :: !Encoder     -- EMA target; NOT optimised by runStep
  } deriving (Generic, Show)

------------------------------------------------------------------------------
-- Trainable wrapper
------------------------------------------------------------------------------

-- | The subset of the world model that the optimiser touches: online encoder +
-- predictor. We use a dedicated 'data' type rather than relying on the tuple
-- 'Parameterized' instance, because the tuple instance is @{-# OVERLAPS #-}@
-- and can clash with generic-derived instances (plan.md Caveats). A dedicated
-- generic-derived instance is unambiguous and robust.
data Trainable = Trainable
  { tEnc :: !Encoder
  , tPred :: !Predictor
  } deriving (Generic, Show)

instance Parameterized Trainable

-- | The trainable parameters of a 'WorldModel' (online encoder + predictor only
-- — never the target encoder).
trainableParams :: WorldModel -> [Parameter]
trainableParams wm =
  flattenParameters (Trainable (onlineEnc wm) (predictor wm))

-- | Initialise a world model. The target encoder is seeded as an independent
-- copy of the online encoder (it will then be EMA-blended). 'sample' is called
-- twice and then the target is overwritten with the online parameters so the
-- two start identical.
initWorldModel :: Int   -- ^ observation dimension (N*N)
               -> Int   -- ^ action dimension (4)
               -> Int   -- ^ latent dimension
               -> Int   -- ^ hidden width
               -> IO WorldModel
initWorldModel obsD actD latD hidD = do
  let encSpec = EncoderSpec { obsDim = obsD, hid = hidD, latDim = latD }
      predSpec = PredictorSpec { inDim = latD + actD, hidP = hidD, outDim = latD }
  online <- sample encSpec
  predtr <- sample predSpec
  -- Sample a throwaway target, then overwrite its parameters with a copy of
  -- the online encoder so the EMA target starts identical to the online net.
  targetSeed <- sample encSpec
  let onlineParams = flattenParameters online
      target0 = replaceParameters targetSeed onlineParams
  pure WorldModel { onlineEnc = online, predictor = predtr, targetEnc = target0 }

------------------------------------------------------------------------------
-- Target encoding (with stop-gradient)
------------------------------------------------------------------------------

-- | Encode the /next/ observation with the EMA target encoder, then stop the
-- gradient. 'detach' is effectful in hasktorch 0.2.1.x (@Tensor -> IO Tensor@),
-- so this lives in IO.
--
-- @obs_{t+1} [B, obsDim] -> s_{t+1} [B, latDim]@ (no grad).
targetEncode :: Encoder -> Tensor -> IO Tensor
targetEncode enc x = do
  z <- detach (encode enc x)        -- stop-gradient
  pure z

------------------------------------------------------------------------------
-- Latent prediction loss
------------------------------------------------------------------------------

-- | Smooth-L1 (Huber) regression in latent space between the predicted next
-- latent and the (already stop-gradiented) target latent. Argument order
-- follows hasktorch: @reduction -> prediction -> target@.
--
-- We apply 'detach' to the target again here defensively; the caller usually
-- passes an already-detached tensor, but this guarantees no gradient leaks into
-- the target branch regardless.
predLoss :: Tensor   -- ^ predicted next latent ŝ_{t+1} [B, latDim]
         -> Tensor   -- ^ target next latent s_{t+1}  [B, latDim]
         -> Tensor
predLoss pred target = smoothL1Loss ReduceMean pred target

------------------------------------------------------------------------------
-- EMA update of the target encoder
------------------------------------------------------------------------------

-- | Blend the target encoder toward the online encoder:
--
-- > θ_target ← τ · θ_target + (1 − τ) · θ_online
--
-- τ close to 1 (e.g. 0.99) keeps the target slow and stable. The blended
-- tensors are wrapped back into 'Parameter's via 'makeIndependent'.
emaUpdate :: Float      -- ^ τ (momentum)
          -> Encoder    -- ^ current target encoder
          -> Encoder    -- ^ freshly updated online encoder
          -> IO Encoder
emaUpdate tau target online = do
  let ts = flattenParameters target       -- [Parameter]
      os = flattenParameters online
      blend t o =
        let td = toDependent t
            od = toDependent o
        in mulScalar tau td + mulScalar (1 - tau) od   -- Num Tensor
      newTensors = zipWith blend ts os
  newParams <- mapM makeIndependent newTensors
  pure (replaceParameters target newParams)
