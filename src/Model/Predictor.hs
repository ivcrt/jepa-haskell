{-|
Module      : Model.Predictor
Description : Action-conditioned latent predictor.

Takes the concatenation @[s_t ; a_t]@ (shape @[B, latDim + actDim]@) and predicts
the next latent @[B, latDim]@. MLP @(latDim + actDim) -> hidden -> latDim@
(default 36 -> 128 -> 32).

See plan.md §5.2.
-}
module Model.Predictor
  ( PredictorSpec(..)
  , Predictor(..)
  , defaultPredictorSpec
  , predictNext
  ) where

import GHC.Generics (Generic)
import Torch

-- | Specification for the predictor. @inDim@ should be @latDim + actDim@.
data PredictorSpec = PredictorSpec
  { inDim  :: !Int   -- ^ input width = latDim + actDim
  , hidP   :: !Int   -- ^ hidden width
  , outDim :: !Int   -- ^ output width (= latDim)
  } deriving (Eq, Show)

-- | Default: 36 -> 128 -> 32 (latDim=32, actDim=4).
defaultPredictorSpec :: Int -> Int -> PredictorSpec
defaultPredictorSpec latD actD =
  PredictorSpec { inDim = latD + actD, hidP = 128, outDim = latD }

-- | Two-layer MLP, ReLU in the middle.
data Predictor = Predictor
  { p0 :: !Linear
  , p1 :: !Linear
  } deriving (Generic, Show)

instance Parameterized Predictor

instance Randomizable PredictorSpec Predictor where
  sample PredictorSpec{..} =
    Predictor <$> sample (LinearSpec inDim hidP)
              <*> sample (LinearSpec hidP outDim)

-- | Forward pass. @s_t@ is @[B, latDim]@, @a_t@ is @[B, actDim]@; they are
-- concatenated along the feature dimension (dim 1) before the MLP.
predictNext :: Predictor -> Tensor -> Tensor -> Tensor
predictNext Predictor{..} s a =
  let x = cat (Dim 1) [s, a]          -- [B, latDim + actDim]
  in linear p1 (relu (linear p0 x))
