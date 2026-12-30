API Reference
=============

Problem and solution types
--------------------------

.. doxygenstruct:: ode::ODEProblem

.. doxygenstruct:: ode::SecondOrderODEProblem

.. doxygenstruct:: ode::SeparableODEProblem

.. doxygenstruct:: ode::Options
   :members:
   :undoc-members:

.. doxygenstruct:: ode::Solution
   :members:
   :undoc-members:

.. doxygenstruct:: ode::StepResult

Controllers and samplers
------------------------

.. doxygenclass:: ode::FixedController
   :members:
   :undoc-members:

.. doxygenclass:: ode::AdaptiveController
   :members:
   :undoc-members:

.. doxygenclass:: ode::BasicSampler

.. doxygenclass:: ode::TEvalSampler

Integration functions
---------------------

.. doxygenfunction:: ode::make_problem

.. doxygenfunction:: ode::make_second_order_problem

.. doxygenfunction:: ode::make_separable

.. doxygenfunction:: ode::solve_ivp(const Problem &prob, Method method, Options opts={})

Runge–Kutta methods and tableaux
--------------------------------

.. doxygenstruct:: ode::Euler

.. doxygenstruct:: ode::RK2

.. doxygenstruct:: ode::RK4

.. doxygenstruct:: ode::RK23

.. doxygenstruct:: ode::RK45

.. doxygenstruct:: ode::RK23Dense

.. doxygenstruct:: ode::RK45Dense

.. doxygenstruct:: ode::RK23Tableau

.. doxygenstruct:: ode::RK45Tableau

.. doxygenstruct:: ode::RK23DenseOutput

.. doxygenstruct:: ode::RK45DenseOutput

Stepper and session types
-------------------------

.. doxygenstruct:: ode::ExplicitRKStepper

.. doxygenstruct:: ode::EmbeddedRKStepper

.. doxygenstruct:: ode::VelocityVerletStepper

.. doxygenstruct:: ode::YoshidaStepper

.. doxygenclass:: ode::IntegratorSession

.. doxygenstruct:: ode::Event
