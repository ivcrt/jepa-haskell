{-|
Module      : Model.Encoder
Description : Online (context) MLP encoder: observation -> latent.

MLP @[obsDim] -> hidden -> [latentDim]@ (default 25 -> 128 -> 32). ReLU between
the two linear layers; the final latent is left raw (no activation), as is
standard for embedding nets.

See plan.md §5.1.
-}
module Model.Encoder
  ( EncoderSpec(..)
  , Encoder(..)
  , defaultEncoderSpec
  , encode
  ) where

import GHC.Generics (Generic)
import Torch

-- | Specification for the encoder.
data EncoderSpec = EncoderSpec
  { obsDim  :: !Int   -- ^ input dimension (N*N)
  , hid     :: !Int   -- ^ hidden width
  , latDim  :: !Int   -- ^ latent dimension
  } deriving (Eq, Show)

-- | Default: 25 -> 128 -> 32 (5×5 grid, latent dim 32).
defaultEncoderSpec :: Int -> EncoderSpec
defaultEncoderSpec obs = EncoderSpec { obsDim = obs, hid = 128, latDim = 32 }

-- | Two-layer MLP. 'Parameterized' and 'Randomizable' instances are derived /
-- defined so it composes with the optimiser and EMA machinery.
data Encoder = Encoder
  { e0 :: !Linear
  , e1 :: !Linear
  } deriving (Generic, Show)

instance Parameterized Encoder

instance Randomizable EncoderSpec Encoder where
  sample EncoderSpec{..} =
    Encoder <$> sample (LinearSpec obsDim hid)
            <*> sample (LinearSpec hid latDim)

-- | Forward pass: @[B, obsDim] -> [B, latDim]@.
encode :: Encoder -> Tensor -> Tensor
encode Encoder{..} = linear e1 . relu . linear e0
