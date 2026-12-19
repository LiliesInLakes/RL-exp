**render mode in gym.make**: determines how env is visualised. <br>
                            *human* mode shows us a sim. <br>
                            *rgb array* returns current state as a numerical array(pixels). ideal if we wan to feed the animation in a neural network directly. <br>
                            *none* runs sim in bg and doesnt show us. it is fast and so good if you want to run a lot of episodes.<br>
                            *ansi* gives in string or text based grid in console<br>
                            <br>
**env.reset**: can add seeds and options also. check the docs<br>
<br>
**env.action_space.sample()**: chooses a random action from the defined actions.
<br><br>
**env.step(action)**: advances env by one timestep by doing chosen action.<br>
                        outputs *observations*: state data or visual frame of env<br>
                                *reward*<br>
                                *terminated*: is bool, if agent reached natural end state or not (like achieved goal or reached failure)<br>
                                *truncated*: is bool, shows if agent was cutoff. could be due to exceeding time limit or something else<br>
                                *info*: is dict, contains arbitrary debugging and diagnostic details<br>
                                <br>
**FlattenObservation(env)**: flattens observation into 1D array. we can extract obs space like FlattenObservation(env).observation_space.shape (this will give all the pixels in single array)<br>
Wrappers:**ClipAction(env)**: Clips any action passed to step to ensure it’s within the valid action space.<br>
        **RescaleAction**: Rescales actions to a different range (useful for algorithms that output actions in [-1, 1] but environment expects [0, 10]).<br>
        **TimeAwareObservation**: Adds information about the current timestep to the observation (sometimes helps with learning). <br>
    We can also unwrap envs<br>
**Boltzmann Q Policy**: softmax on probability of choosing action, 𝑃(𝑎)=exp(𝑄(𝑠,𝑎)÷𝜏)∑𝑎′exp(𝑄(𝑠,𝑎′)÷𝜏)<br>
**Multi Layer Perceptron**: has input layer, hidden layer and output layer. learning way fwd prop and back prop. error calc. <br>
**.sample**:Helps rl do both exploration and exploitation. makes choosing action stochastic <br>
