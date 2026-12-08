"""The explorer, plus the PARENT CLASSES of every object in the game.

Entity and MapObject are written here because Character is the simplest game
object. artifact.py and enemy.py import MapObject from this file.

Computer Programming lessons used here:

    ABSTRACTION    Entity and MapObject are abstract classes (ABC). They say WHAT
                   every game object must be able to do, not HOW. You can never
                   create an Entity or a MapObject directly.
    ENCAPSULATION  Data is kept in private attributes (two underscores, like
                   self.__balance in BankAccountV2). Other code can only READ it
                   through a getter or @property. There are no setters, so the
                   data cannot be changed by mistake.
    INHERITANCE    Child classes reuse the parent's code with super().__init__().
    POLYMORPHISM   Every child class has the same method names (describe,
                   get_action, get_reward, get_cost, standing_spots), but each one
                   gives its own answer.

The class family ("is-a" relationships):

    Entity (abstract)             every object has an id        (this file)
     |-- Character                the explorer                  (this file)
     |-- MapObject (abstract)     an Entity with a position     (this file)
          |-- Artifact            a reward we COLLECT           (artifact.py)
          |-- Enemy               a blocker we ENGAGE           (enemy.py)

    Character      = single inheritance   (one parent: Entity)
    Artifact/Enemy = multilevel           (Entity -> MapObject -> Artifact)
    MapObject      = hierarchical         (two children: Artifact and Enemy)

What happens when we write   Artifact("a1", position, 50)   (step by step):

    1. Artifact.__init__ runs (artifact.py).
    2. It calls super().__init__("a1", position)  -> MapObject.__init__ runs.
    3. MapObject.__init__ calls super().__init__("a1") -> Entity.__init__ runs
       and stores the id in the private attribute __entity_id.
    4. Back in MapObject.__init__: the position is stored in __position.
    5. Back in Artifact.__init__: the value is stored in __value.
    So ONE object ends up holding data from THREE classes.

Where these classes are used:
    - controller.py builds Artifact and Enemy objects from the snapshot and the
      planner calls their shared methods (get_action, get_reward, ...).
    - level_generator.py builds Character, Artifact and Enemy objects and gives
      them to the workbench adapters (to_character_definition, ...), which read
      the read-only properties (agent_id, artifact_id, position, value, ...).
"""
# "abc" = Abstract Base Classes, a module from Python's standard library.
#   ABC            -> inherit from it to make OUR class an abstract class.
#   abstractmethod -> a decorator that marks a method as "every child class
#                     MUST write its own version of this method".
from abc import ABC, abstractmethod


# ------------------------------------------------- PARENT CLASS: Entity
class Entity(ABC):
    """ABSTRACTION: the general idea of "something in the game"."""
    # Because Entity inherits from ABC and has an @abstractmethod (describe),
    # Python REFUSES to create it directly:
    #     Entity("x")      -> TypeError: Can't instantiate abstract class
    # Only a child class that writes its own describe() can be created.

    def __init__(self, entity_id):
        # __init__ is the CONSTRUCTOR: it runs once, when the object is made.
        # Two underscores in front of the name make the attribute PRIVATE
        # (ENCAPSULATION). Python secretly renames it to _Entity__entity_id
        # ("name mangling"), so writing  obj.__entity_id  outside this class
        # gives an AttributeError. The only way to read it is get_id() below.
        self.__entity_id = entity_id

    def get_id(self):
        """Accessor (getter). There is no setter, so the id never changes."""
        # Child classes cannot see self.__entity_id directly (name mangling),
        # so they call self.get_id() instead (see Character.agent_id below).
        return self.__entity_id

    @abstractmethod                         # ABSTRACTION: a "promise" only
    def describe(self):
        """Every child class MUST write its own describe()."""
        pass                                # no body here: children fill it in

    def __str__(self):
        # __str__ is a "magic method": Python calls it for print(obj) and
        # str(obj). It is written ONCE here, but it calls describe(), which is
        # different in every child class. That is POLYMORPHISM:
        #     print(Character("hero"))      -> Explorer 'hero'
        #     print(Artifact("a1", p, 50))  -> Artifact 'a1' worth 50 points at ...
        #     print(Enemy("e1", p, 10))     -> Enemy 'e1' with penalty 10 at ...
        return self.describe()


# ---------------------------------------------- PARENT CLASS: MapObject
class MapObject(Entity):
    """An Entity that sits on one tile of the map (multilevel inheritance)."""
    # MapObject inherits from Entity, so it already HAS get_id(), __str__()
    # and the abstract describe(). It does NOT write describe(), so it is still
    # abstract. It also ADDS four more abstract methods below.

    def __init__(self, entity_id, position):
        # INHERITANCE: we do not repeat Entity's code. super() means "my parent
        # class", so this line runs Entity.__init__, which stores the id.
        super().__init__(entity_id)
        # ENCAPSULATION: the position is private too (renamed _MapObject__position).
        self.__position = position

    @property                               # read it like a variable: obj.position
    def position(self):
        # @property turns this method into a READ-ONLY attribute:
        #     obj.position         works   (no brackets needed)
        #     obj.position = x     fails   (we never wrote a @position.setter)
        # The workbench adapters read obj.position, so the name must stay.
        return self.__position

    # ABSTRACTION: Artifact and Enemy must each fill in these four methods.
    # Thanks to them, controller.py can handle an Artifact and an Enemy with the
    # SAME code, without asking "which class are you?" (POLYMORPHISM).

    @abstractmethod
    def get_action(self):
        """The WorldAction that uses this object (COLLECT or ENGAGE)."""
        pass

    @abstractmethod
    def standing_spots(self):
        """The tiles where the explorer must stand to do get_action()."""
        pass

    @abstractmethod
    def get_reward(self):
        """Points we earn by using this object."""
        pass

    @abstractmethod
    def get_cost(self):
        """Extra cost we pay by using this object (on top of the action)."""
        pass


# ---------------------------------------------------------- Character
class Character(Entity):
    """The explorer.

    INHERITANCE: a Character is-an Entity (single inheritance).
    It only keeps its id. Where the explorer stands is read from the snapshot
    (state.agent_position), so it is never stored here.
    """

    # ": str" and "-> None" are TYPE HINTS: notes for the reader that say
    # "agent_id should be a string" and "this returns nothing". Python does not
    # check them. The workbench requires this exact signature: Character(agent_id).
    def __init__(self, agent_id: str) -> None:
        super().__init__(agent_id)          # the parent class (Entity) stores the id

    @property
    def agent_id(self) -> str:
        # Read-only property with the name the workbench expects (agent_id).
        # We cannot write self.__entity_id here (it is private to Entity), so we
        # ask the parent through its getter: this is ENCAPSULATION at work.
        return self.get_id()

    # POLYMORPHISM: Character's own version of describe(). Writing it here is
    # what makes Character a "concrete" class that we are allowed to create.
    def describe(self):
        # An f-string: the part inside {} is replaced by its value.
        return f"Explorer '{self.agent_id}'"
