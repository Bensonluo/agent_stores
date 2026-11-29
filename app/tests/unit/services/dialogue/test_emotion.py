"""Emotion screening for human-handoff escalation (deterministic keywords)."""

from app.services.dialogue.emotion import assess_emotion, intensity, trajectory_escalation


class TestAnger:
    def test_anger_keyword_escalates(self):
        signal = assess_emotion("你们就是骗子，气死我了")
        assert signal.should_escalate
        assert signal.signal_class == "anger"
        assert "骗子" in signal.matched

    def test_english_anger_escalates(self):
        assert assess_emotion("this is a scam!").should_escalate

    def test_mild_dissatisfaction_does_not_escalate(self):
        """“有点失望” alone is not anger — keep the bot on it."""
        assert not assess_emotion("有点失望，但还能接受").should_escalate


class TestFrustration:
    def test_repeated_failure_escalates(self):
        signal = assess_emotion("还是没收到退款")
        assert signal.should_escalate
        assert signal.signal_class == "frustration"

    def test_completion_marker_required_for_counts(self):
        """“第三次下单” is benign; “第三次了” is exasperation."""
        assert not assess_emotion("第三次下单有优惠吗").should_escalate
        assert assess_emotion("都第三次了还不行").should_escalate

    def test_unresolved_marker_escalates(self):
        assert assess_emotion("问题一直没解决").should_escalate


class TestBenign:
    def test_plain_question_is_neutral(self):
        assert not assess_emotion("退货政策是什么").should_escalate

    def test_greeting_is_neutral(self):
        assert not assess_emotion("你好，我想查一下物流").should_escalate

    def test_empty_message_is_neutral(self):
        signal = assess_emotion("")
        assert not signal.should_escalate
        assert signal.signal_class == ""

    def test_shipping_status_update_not_frustration(self):
        assert not assess_emotion("物流还在运输中，预计明天到").should_escalate


class TestTrajectory:
    """B3: mild negativity that PERSISTS across turns escalates. A strong
    word escalates on its own already, so the only trend the bot can
    observe is a customer who keeps complaining mildly — each turn below
    the single-message bar. Pinned: current turn must carry signal, the
    window needs enough history, and silence in between breaks the trend.
    """

    def test_persistent_mild_complaints_escalate(self):
        prior = ["有点失望", "怎么还没解决", "不太满意"]
        assert trajectory_escalation(prior, "太慢了") is True

    def test_one_complaint_then_normal_turns_does_not(self):
        prior = ["有点失望", "好的", "谢谢", "好的"]
        assert trajectory_escalation(prior, "太慢了") is False

    def test_polite_current_never_escalates_from_window_alone(self):
        prior = ["有点失望", "怎么还没解决", "不太满意"]
        assert trajectory_escalation(prior, "谢谢，麻烦你了") is False

    def test_no_history_does_not_escalate(self):
        assert trajectory_escalation([], "太慢了") is False

    def test_window_covers_only_the_last_four_turns(self):
        prior = ["有点失望", "怎么还没解决", "无语", "好的", "谢谢", "好的"]
        assert trajectory_escalation(prior, "太慢了") is False

    def test_english_persistent_complaints_escalate(self):
        prior = ["not happy with this", "still waiting"]
        assert trajectory_escalation(prior, "this is frustrating") is True

    def test_english_polite_current_does_not(self):
        prior = ["not happy with this", "still waiting"]
        assert trajectory_escalation(prior, "thanks, that helped") is False

    def test_intensity_ranks_mild_below_frustration_below_anger(self):
        assert intensity("有点失望") < intensity("还是不行") < intensity("气死我了")
        assert intensity("谢谢") == 0

    def test_strong_words_still_escalate_singly(self):
        assert assess_emotion("气死我了").should_escalate is True

    def test_blank_inputs_are_not_negative(self):
        assert trajectory_escalation(["有点失望", "太慢了"], "") is False


class TestTrajectoryIntegration:
    """Real compiled graph, history wired."""

    async def test_persistent_tone_triggers_handoff_with_trajectory_reason(self):
        from app.services.evaluation.conversation_farm import build_farm_harness

        chat, registry, handoff, _llm, history = build_farm_harness(with_history=True)
        assert history is not None
        for message in ["有点失望", "怎么还没解决", "不太满意", "太慢了"]:
            history.record("user", message)
            response = await chat.process_message(1, message, 1)
            history.record("assistant", response.content)
        assert response.intent == "handoff"
        assert handoff.calls and handoff.calls[-1]["reason"] == "emotion_trajectory"

    async def test_single_mild_complaint_does_not_escalate(self):
        from app.services.evaluation.conversation_farm import build_farm_harness

        chat, _registry, handoff, _llm, history = build_farm_harness(with_history=True)
        assert history is not None
        history.record("user", "有点失望")
        response = await chat.process_message(1, "有点失望", 1)
        assert handoff.calls == []
        assert response.intent != "handoff"
