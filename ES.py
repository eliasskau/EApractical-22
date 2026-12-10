import numpy as np
# you need to install this package `ioh`. Please see documentations here: 
# https://iohprofiler.github.io/IOHexp/ and
# https://pypi.org/project/ioh/
from ioh import get_problem, logger, ProblemClass

budget = 50000
dimension = 10

# To make your results reproducible (not required by the assignment), you could set the random seed by
# `np.random.seed(some integer, e.g., 42)`

def studentnumber1_studentnumber2_ES(problem, mu=15, lam=100, sigma_type="individual", selection="comma"):
    # hint: F18 and F19 are Boolean problems. Consider how to present bitstrings as real-valued vectors in ES
    # initial_pop = ... make sure you randomly create the first population

    # `problem.state.evaluations` counts the number of function evaluation automatically,
    # which is incremented by 1 whenever you call `problem(x)`.
    # You could also maintain a counter of function evaluations if you prefer.

    # number of variables and the search box of BBOB
    n = problem.meta_data.n_variables
    lower = -5.0
    upper = 5.0

    # learning rates from the lecture
    tau_global = 1 / np.sqrt(2 * n)
    tau_local = 1 / np.sqrt(2 * np.sqrt(n))
    tau_one = 1 / np.sqrt(n)

    # first population: random points in the box, every step size starts at 1
    parents_x = np.random.uniform(lower, upper, size=(mu, n))
    if sigma_type == "individual":
        parents_sigma = np.ones((mu, n))
    else:
        parents_sigma = np.ones((mu, 1))

    parents_f = np.zeros(mu)
    for i in range(mu):
        parents_f[i] = problem(parents_x[i])

    while problem.state.evaluations < budget:
        # please implement the mutation, crossover, selection here
        # .....
        # this is how you evaluate one solution `x`
        # f = problem(x)

        # global intermediate recombination of the step sizes
        mean_sigma = np.mean(parents_sigma, axis=0)

        children_x = []
        children_sigma = []
        children_f = []

        for i in range(lam):
            if problem.state.evaluations >= budget:
                break

            # intermediate recombination of x: mean of two random parents
            p1, p2 = np.random.choice(mu, 2, replace=False)
            x = (parents_x[p1] + parents_x[p2]) / 2

            # mutate sigma first (log-normal)
            if sigma_type == "individual":
                sigma = mean_sigma * np.exp(tau_global * np.random.normal() + tau_local * np.random.normal(size=n))
            else:
                sigma = mean_sigma * np.exp(tau_one * np.random.normal())
            sigma = np.maximum(sigma, 1e-10)

            # then mutate x with the new sigma, and stay inside the box
            x = x + sigma * np.random.normal(size=n)
            x = np.clip(x, lower, upper)

            children_x.append(x)
            children_sigma.append(sigma)
            children_f.append(problem(x))

        # stop if the budget ran out before we had enough children
        if len(children_f) < mu:
            break

        children_x = np.array(children_x)
        children_sigma = np.array(children_sigma)
        children_f = np.array(children_f)

        # selection: comma = only children, plus = parents and children together
        if selection == "comma":
            pool_x = children_x
            pool_sigma = children_sigma
            pool_f = children_f
        else:
            pool_x = np.concatenate([parents_x, children_x])
            pool_sigma = np.concatenate([parents_sigma, children_sigma])
            pool_f = np.concatenate([parents_f, children_f])

        # BBOB is minimisation, so the smallest f values are the best
        best = np.argsort(pool_f)[:mu]
        parents_x = pool_x[best]
        parents_sigma = pool_sigma[best]
        parents_f = pool_f[best]

    # no return value needed 


def create_problem(fid: int):
    # Declaration of problems to be tested.
    problem = get_problem(fid, dimension=dimension, instance=1, problem_class=ProblemClass.BBOB)

    # Create default logger compatible with IOHanalyzer
    # `root` indicates where the output files are stored.
    # `folder_name` is the name of the folder containing all output. You should compress the folder 'run' and upload it to IOHanalyzer.
    l = logger.Analyzer(
        root="data",  # the working directory in which a folder named `folder_name` (the next argument) will be created to store data
        folder_name="run",  # the folder name to which the raw performance data will be stored
        algorithm_name="evolution strategy",  # name of your algorithm
        algorithm_info="Practical assignment part2 of the EA course",
    )
    # attach the logger to the problem
    problem.attach_logger(l)
    return problem, l


if __name__ == "__main__":
    np.random.seed(42)
    # this how you run your algorithm with 20 repetitions/independent run
    F23, _logger = create_problem(23)
    for run in range(20): 
        studentnumber1_studentnumber2_ES(F23)
        F23.reset() # it is necessary to reset the problem after each independent run
    _logger.close() # after all runs, it is necessary to close the logger to make sure all data are written to the folder


