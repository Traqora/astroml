"""Tests for FixtureGenerator.

Resolves #1388: Validates FixtureConfig defaults, generate_pytest_fixture(),
generate_sqlalchemy_fixture(), generate_mock_fixture(), and
_generate_sample_data() for every supported return_type, including the
pandas-dependent "pd.DataFrame" branch and the unknown-type fallback. No
external services are involved, so no mocking is required beyond
controlling config and sample counts.
"""

from __future__ import annotations

import uuid

from astroml.llm.testing.fixtures.generator import FixtureConfig, FixtureGenerator


class TestFixtureConfig:
    """Tests for the FixtureConfig dataclass defaults."""

    def test_defaults(self):
        config = FixtureConfig()
        assert config.domain == "general"
        assert config.include_mocks is True
        assert config.realistic_data is True
        assert config.num_samples == 5

    def test_custom_values(self):
        config = FixtureConfig(
            domain="fraud", include_mocks=False, realistic_data=False, num_samples=10
        )
        assert config.domain == "fraud"
        assert config.include_mocks is False
        assert config.realistic_data is False
        assert config.num_samples == 10


class TestFixtureGeneratorInit:
    """Tests for construction."""

    def test_uses_default_config_when_none_given(self):
        generator = FixtureGenerator()
        assert generator.config == FixtureConfig()

    def test_uses_provided_config(self):
        config = FixtureConfig(domain="custom")
        generator = FixtureGenerator(config=config)
        assert generator.config is config


class TestGeneratePytestFixture:
    """Tests for generate_pytest_fixture()."""

    def test_generates_fixture_with_given_name_and_return_type(self):
        generator = FixtureGenerator()
        result = generator.generate_pytest_fixture("my_fixture", return_type="dict")
        assert "@pytest.fixture" in result
        assert "def my_fixture() -> dict:" in result
        assert "return {" in result

    def test_default_return_type_is_dict(self):
        generator = FixtureGenerator()
        result = generator.generate_pytest_fixture("my_fixture")
        assert "-> dict:" in result

    def test_str_return_type_embeds_string_literal(self):
        generator = FixtureGenerator()
        result = generator.generate_pytest_fixture("my_fixture", return_type="str")
        assert "return 'test_string'" in result


class TestGenerateSqlalchemyFixture:
    """Tests for generate_sqlalchemy_fixture()."""

    def test_generates_factory_fixture_with_expected_structure(self):
        generator = FixtureGenerator()
        result = generator.generate_sqlalchemy_fixture("User", {"name": "str", "age": "int"})
        assert "@pytest.fixture" in result
        assert "def create_user(db_session) -> Callable[..., User]:" in result
        assert "def _factory(name: str, age: int) -> User:" in result
        assert "instance = User(" in result
        assert "name=name," in result
        assert "age=age," in result
        assert "db_session.add(instance)" in result
        assert "db_session.commit()" in result
        assert "return instance" in result

    def test_empty_fields_yields_no_params_and_no_assignments(self):
        generator = FixtureGenerator()
        result = generator.generate_sqlalchemy_fixture("Thing", {})
        assert "def _factory() -> Thing:" in result
        assert "Thing(\n\n        )" in result or "Thing(\n        )" in result


class TestGenerateMockFixture:
    """Tests for generate_mock_fixture()."""

    def test_generates_mock_fixture_with_lowercased_name(self):
        generator = FixtureGenerator()
        result = generator.generate_mock_fixture("UserService")
        assert "@pytest.fixture" in result
        assert "def mock_userservice():" in result
        assert "MagicMock(spec=UserService)" in result
        assert "return mock" in result


class TestGenerateSampleData:
    """Tests for the internal _generate_sample_data() dispatcher."""

    def test_dict_type_returns_expected_keys(self):
        generator = FixtureGenerator()
        data = generator._generate_sample_data("dict")
        assert set(data.keys()) == {"id", "name", "created_at", "active"}
        assert uuid.UUID(data["id"])  # valid UUID string
        assert data["active"] is True

    def test_list_type_returns_num_samples_items(self):
        generator = FixtureGenerator(config=FixtureConfig(num_samples=3))
        data = generator._generate_sample_data("list")
        assert len(data) == 3
        assert all("id" in item and "value" in item for item in data)
        assert [item["value"] for item in data] == [0, 1, 2]

    def test_str_type_returns_fixed_string(self):
        generator = FixtureGenerator()
        assert generator._generate_sample_data("str") == "test_string"

    def test_int_type_returns_fixed_int(self):
        generator = FixtureGenerator()
        assert generator._generate_sample_data("int") == 42

    def test_float_type_returns_fixed_value(self):
        generator = FixtureGenerator()
        assert generator._generate_sample_data("float") == 42

    def test_bool_type_returns_true(self):
        generator = FixtureGenerator()
        assert generator._generate_sample_data("bool") is True

    def test_dataframe_type_returns_dict_with_expected_columns(self):
        generator = FixtureGenerator()
        data = generator._generate_sample_data("pd.DataFrame")
        assert set(data.keys()) == {"id", "value", "timestamp"}
        assert len(data["id"]) == 5
        assert list(data["value"].values()) == [0, 1, 2, 3, 4]

    def test_unknown_type_returns_none(self):
        generator = FixtureGenerator()
        assert generator._generate_sample_data("unknown_type") is None
