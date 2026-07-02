{-# LANGUAGE DeriveGeneric #-}
{-|
Module      : Env.GridWorld
Description : Minimal self-contained gridworld environment (pure Haskell).

A tiny N×N gridworld. The agent is at @(row, col)@. Four discrete actions
(@Up | Down | Left | Right@). Dynamics are deterministic: a move against a
border leaves the position unchanged (clamp to edges).

Observations are a flat one-hot encoding of the position, shape @[N*N]@ (25 for
N=5). Actions are one-hot of shape @[4]@. No reward — JEPA is self-supervised.

See plan.md §3.
-}
module Env.GridWorld
  ( -- * Environment
    GridWorld(..)
  , defaultGrid
  , Size
  , Pos
  , sizeN
  , obsDim
  , actDim
    -- * Actions
  , Action(..)
  , allActions
  , actionIndex
    -- * Dynamics
  , step
    -- * Tensor encodings
  , obsToTensor
  , actionToTensor
  , posToIndex
  , indexToPos
  ) where

import GHC.Generics (Generic)
import Torch

------------------------------------------------------------------------------
-- Types
------------------------------------------------------------------------------

-- | Grid edge length. N=5 → 25 cells.
type Size = Int

-- | @(row, col)@, both 0-indexed, in @[0, N-1]@.
type Pos = (Int, Int)

-- | The environment is fully described by its edge length (positions are passed
-- in explicitly, so the world itself is stateless).
newtype GridWorld = GridWorld { size :: Size }
  deriving (Show, Eq, Generic)

-- | Default 5×5 grid.
defaultGrid :: GridWorld
defaultGrid = GridWorld 5

-- | Convenience accessor for the edge length.
sizeN :: GridWorld -> Int
sizeN = size

-- | Observation dimension = N*N (flat one-hot of the position).
obsDim :: GridWorld -> Int
obsDim g = sizeN g * sizeN g

-- | Action dimension = 4 (number of discrete actions).
actDim :: Int
actDim = 4

-- | Discrete actions, indexable 0..3 via 'Enum'.
data Action = Up | Down | Left | Right
  deriving (Show, Eq, Ord, Enum, Bounded)

-- | All actions, in index order.
allActions :: [Action]
allActions = [minBound .. maxBound]

-- | The integer index of an action (0..3), matching its 'Enum' order.
actionIndex :: Action -> Int
actionIndex = fromEnum

------------------------------------------------------------------------------
-- Dynamics
------------------------------------------------------------------------------

-- | Deterministic transition. Moves against a border keep the agent in place
-- (clamp to the valid range rather than wrapping).
step :: GridWorld -> Pos -> Action -> Pos
step g (r, c) a =
  let n   = sizeN g
      hi  = n - 1
      clamp x = max 0 (min hi x)
  in case a of
       Up    -> (clamp (r - 1), c)
       Down  -> (clamp (r + 1), c)
       Left  -> (r, clamp (c - 1))
       Right -> (r, clamp (c + 1))

------------------------------------------------------------------------------
-- Index <-> position conversions
------------------------------------------------------------------------------

-- | Flatten @(row, col)@ to a linear cell index in @[0, N*N-1]@ (row-major).
posToIndex :: GridWorld -> Pos -> Int
posToIndex g (r, c) = r * sizeN g + c

-- | Inverse of 'posToIndex'.
indexToPos :: GridWorld -> Int -> Pos
indexToPos g idx = (idx `div` n, idx `mod` n)
  where n = sizeN g

------------------------------------------------------------------------------
-- Tensor encodings
------------------------------------------------------------------------------

-- | One-hot flat observation @[N*N]@ (Float). Cell of the current position is
-- 1, all others 0.
obsToTensor :: GridWorld -> Pos -> Tensor
obsToTensor g pos =
  let n  = sizeN g
      k  = posToIndex g pos
      -- Build the one-hot vector as a Haskell list, then convert. Using a list
      -- is clear and the vector is tiny (25 entries).
      xs = [ if i == k then 1.0 else 0.0 | i <- [0 .. n * n - 1] ] :: [Float]
  in asTensor xs

-- | One-hot action encoding @[4]@ (Float).
actionToTensor :: Action -> Tensor
actionToTensor a =
  let k  = actionIndex a
      xs = [ if i == k then 1.0 else 0.0 | i <- [0 .. actDim - 1] ] :: [Float]
  in asTensor xs
