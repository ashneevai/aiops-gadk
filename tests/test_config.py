from aiops_gadk.config import Settings, load_settings


def test_load_settings_builds_model_armor_template_name() -> None:
    settings = load_settings(
        {
            "GOOGLE_CLOUD_PROJECT": "example-project",
            "GOOGLE_CLOUD_LOCATION": "us-central1",
            "MODEL_ARMOR_TEMPLATE_ID": "aiops-guardrail",
            "ENABLE_CLOUD_TRACE": "true",
            "VERTEX_AI_TEMPERATURE": "0.4",
        }
    )

    assert settings.project_id == "example-project"
    assert settings.enable_cloud_trace is True
    assert settings.temperature == 0.4
    assert (
        settings.model_armor_template_name
        == "projects/example-project/locations/us-central1/templates/aiops-guardrail"
    )


def test_full_model_armor_template_name_is_preserved() -> None:
    template = "projects/p/locations/us-central1/templates/t"
    settings = Settings(project_id="p", model_armor_template_id=template)

    assert settings.model_armor_template_name == template
