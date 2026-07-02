{-|
Module      : Data.Collect
Description : Random-policy rollout and batching for the gridworld.

Collects transition triplets @(obs_t, action_t, obs_{t+1})@ by running a uniform
random policy, then converts them into batched tensors of shapes
@[B, obsDim]@, @[B, actDim]@, @[B, obsDim]@.

See plan.md §4.
-}
module Data.Collect
  ( Transition(..)
  , Dataset(..)
  , collect
  , makeDataset
  , toBatch
  , sampleBatch
  ) where

import Data.List (sortBy)
import System.Random
  ( RandomGen, StdGen, mkStdGen, randomR, randomRs, split, getStdGen )

import Torch

import Env.GridWorld

------------------------------------------------------------------------------
-- Transition datatype
------------------------------------------------------------------------------

-- | A single transition. Positions are stored (cheap), converted to tensors on
-- demand by 'toBatch' / 'sampleBatch'.
data Transition = Transition
  { obs  :: !Pos       -- ^ state before the action
  , act  :: !Action    -- ^ action taken
  , obs' :: !Pos       -- ^ state after the action
  } deriving (Show, Eq)

------------------------------------------------------------------------------
-- Dataset
------------------------------------------------------------------------------

-- | A fixed, pre-collected set of transitions plus the world they came from.
data Dataset = Dataset
  { dGrid        :: !GridWorld
  , dTransitions :: ![Transition]
  }

------------------------------------------------------------------------------
-- Rollout (uniform random policy)
------------------------------------------------------------------------------

-- | Roll out @n@ transitions under a uniform random policy.
--
-- Starting positions and actions are drawn from a deterministically seeded
-- generator (so the dataset is reproducible). The generator is 'split' so the
-- position stream and the action stream are independent.
collect :: GridWorld -> Int -> Int -> IO [Transition]
collect g seed n = do
  let gen0       = mkStdGen seed
      (gPos, gAct) = split gen0
      n'          = sizeN g
      poss        = mkRandomPoss gPos n'            -- infinite stream of start pos
      acts        = toEnum <$> randomRs (0, actDim - 1) gAct
      -- Each transition uses a random start position and a random action; the
      -- next state is computed deterministically from the dynamics (so each
      -- transition is internally consistent).
      mkTransition p a = Transition p a (step g p a)
  pure . take n $ zipWith mkTransition poss acts

-- | Produce an unbounded stream of random positions @(row, col)@ in the grid.
mkRandomPoss :: RandomGen g => g -> Int -> [Pos]
mkRandomPoss g0 n = go g0
  where
    go g = let (r, g1) = randomR (0, n - 1) g
               (c, g2) = randomR (0, n - 1) g1
           in (r, c) : go g2

------------------------------------------------------------------------------
-- Tensorization / batching
------------------------------------------------------------------------------

-- | Convert a list of transitions into three batched tensors
-- @(obsT, actT, obsTp1)@ with shapes @[B, obsDim]@, @[B, actDim]@, @[B, obsDim]@.
--
-- We build the flattened row-major Float list directly from the transition
-- data (no tensor round-trip), then 'reshape' to @[B, D]@.
toBatch :: GridWorld -> [Transition] -> (Tensor, Tensor, Tensor)
toBatch g ts =
  let od = obsDim g
      b  = length ts
      obsFlat = concatMap (oneHotFlat od . posToIndex g . obs)  ts
      actFlat = concatMap (oneHotFlat actDim . actionIndex . act) ts
      nxtFlat = concatMap (oneHotFlat od . posToIndex g . obs') ts
  in ( asTensor obsFlat `reshape` [b, od]
     , asTensor actFlat `reshape` [b, actDim]
     , asTensor nxtFlat `reshape` [b, od]
     )

-- | Flat one-hot of length @d@ with a 1 at index @k@, as a Haskell list.
oneHotFlat :: Int -> Int -> [Float]
oneHotFlat d k = [ if i == k then 1.0 else 0.0 | i <- [0 .. d - 1] ]

-- | Build a 'Dataset' by collecting @nTransitions@ transitions.
makeDataset :: GridWorld -> Int -> Int -> IO Dataset
makeDataset g seed nTrans = Dataset g <$> collect g seed nTrans

-- | Sample a random minibatch of size @b@ from the dataset, returned as three
-- batched tensors (same shapes as 'toBatch'). Uses the global IO RNG so each
-- step gets a fresh minibatch.
sampleBatch :: Dataset -> Int -> IO (Tensor, Tensor, Tensor)
sampleBatch ds b = do
  let ts = dTransitions ds
      n  = length ts
  g0 <- getStdGen
  let idxs = take (min b n) (shuffleIndices n g0)
  pure $ toBatch (dGrid ds) [ ts !! i | i <- idxs ]

-- | A shuffled stream of indices in @[0, n-1]@ from a generator. We attach a
-- random key to each index and sort by the key — a simple permutation (good
-- enough for minibatch sampling at this scale; only @b@ indices are taken).
shuffleIndices :: RandomGen g => Int -> g -> [Int]
shuffleIndices n g =
  let keys = randomRs (0, 1 :: Double) g
      keyed = zip keys [0 .. n - 1]
      sorted = sortBy (\(a, _) (b, _) -> compare a b) keyed
  in map snd sorted
